"""Turn played deals into plain data and into a page to step through them."""
import json
from functools import partial
from html import escape
from pathlib import Path

import jax
import numpy as np

from . import engine, ppo
from .actions import ACE, ACTION_CARD, ACTION_KIND, ACTION_SET, LAY, SET_MASK
from .evaluate import play_deal
from .models import as_players, team_params

_step, _legal, _observe = jax.jit(engine.step), jax.jit(engine.legal_actions), jax.jit(engine.observe)


_log_policy = jax.jit(ppo.log_policy)


def ids(mask):
    return np.flatnonzero(np.asarray(mask)).tolist()


def describe(action, table):
    """[card, cards it takes]. `table` lists the cards on the table."""
    taken = table if ACTION_KIND[action] == ACE else ids(SET_MASK[ACTION_SET[action]])
    return [int(ACTION_CARD[action]), sorted(taken)]


def record(start, actions, names, models=(None,) * 4, title=None):
    """One deal as plain data. Every position comes straight from the engine.

    names[i] is shown for seat i. If models[i] is a network, the chances it gives
    to each legal move of seat i are recorded, from what that seat could see.
    """
    state = start
    positions, moves = [np.asarray(state.where).tolist()], []
    for action in map(int, actions):
        seat = int(engine.current_seat(state))
        legal = _legal(state)
        table = ids(state.where == engine.TABLE)
        options = ids(legal)
        after = _step(state, action)
        move = {
            "seat": seat,
            "move": describe(action, table),
            "captures": bool(ACTION_KIND[action] != LAY),
            "options": [describe(a, table) for a in options],
            "scopa": bool((after.scopas != state.scopas).any()),
            "scopas": np.asarray(after.scopas).tolist(),
        }
        model = models[seat]
        if model is not None and model.is_network:
            chances = np.exp(np.asarray(_log_policy(model.params, _observe(state, seat), legal)))
            move |= {"model": model.name, "chances": [round(float(chances[a]), 3) for a in options]}
        if int(state.t) == 39:
            won = set(move["move"][1]) | {move["move"][0]} if move["captures"] else set()
            move["leftovers"] = sorted((set(table) | {move["move"][0]}) - won)
            move["leftovers_to"] = int(after.last_capture)
        moves.append(move)
        state = after
        positions.append(np.asarray(state.where).tolist())
    points = {k: np.asarray(v).tolist() for k, v in engine.points(state)._asdict().items()}
    title = title or f"{names[0]} v {names[1]}"
    return {"names": list(names), "title": title, "positions": positions, "moves": moves, "points": points}


@partial(jax.jit, static_argnums=3)
def _actions(key, start, params, acts):
    a, b = as_players(acts, params)
    return play_deal(key, start, (a, b, a, b))[1]


def play(a, b, seed):
    """Play and record one deal between two models, a in seats 0 and 2.

    The seed fixes the cards, the leader (seed % 4) and every random choice.
    """
    k_deal, k_play = jax.random.split(jax.random.PRNGKey(seed))
    start = engine.new_deal(k_deal, seed % 4)
    models = (a, b, a, b)
    actions = _actions(k_play, start, team_params(a, b), (a.act, b.act))
    return record(start, actions, [m.name for m in models], models)


def page(games, back=None, note=""):
    """A complete page. `back` is the address of a page to return to, `note` a line about the games."""
    template = Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
    data = json.dumps(games, separators=(",", ":")).replace("<", "\\u003c")  # names cannot close the script
    top = (f'<a href="{back}">All matches</a>' if back else "") + (f"<p>{escape(note)}</p>" if note else "")
    template = template.replace("<!--BACK-->", top)
    return template.replace("/*GAMES*/[]", data)
