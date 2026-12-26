"""Play deals between baseline players and write a page to study them.

    python scripts/replay.py --out replay.html greedy:random:1 careful:greedy:7

Each game is teamA:teamB:seed. Team A sits in seats 0 and 2. The seed fixes the
deal, the leader (seed % 4) and every random choice.
"""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from scopai import engine
from scopai.actions import ACE, ACTION_CARD, ACTION_KIND, ACTION_SET, LAY, SET_MASK
from scopai.players import careful_player, greedy_player, random_player

PLAYERS = {"random": random_player, "greedy": greedy_player, "careful": careful_player}
_step, _legal, _observe = jax.jit(engine.step), jax.jit(engine.legal_actions), jax.jit(engine.observe)


def ids(mask):
    return np.flatnonzero(np.asarray(mask)).tolist()


def play(team_a, team_b, seed):
    """One deal as plain data. Every position comes straight from the engine."""
    key, sub = jax.random.split(jax.random.PRNGKey(seed))
    state = engine.new_deal(sub, seed % 4)
    players = [jax.jit(PLAYERS[n]) for n in (team_a, team_b, team_a, team_b)]
    positions, moves = [np.asarray(state.where).tolist()], []
    while not engine.is_done(state):
        key, sub = jax.random.split(key)
        seat = int(engine.current_seat(state))
        legal = _legal(state)
        table = ids(state.where == engine.TABLE)
        action = int(players[seat](sub, _observe(state, seat), legal))

        def describe(a):
            taken = table if ACTION_KIND[a] == ACE else ids(SET_MASK[ACTION_SET[a]])
            return [int(ACTION_CARD[a]), taken]

        after = _step(state, action)
        last = int(state.t) == 39
        moves.append(
            {
                "seat": seat,
                "move": describe(action),
                "captures": bool(ACTION_KIND[action] != LAY),
                "options": [describe(a) for a in ids(legal)],
                "scopa": bool((after.scopas != state.scopas).any()),
                "scopas": np.asarray(after.scopas).tolist(),
            }
        )
        if last:
            on_table = set(table) | {int(ACTION_CARD[action])}
            won = set(describe(action)[1]) | {int(ACTION_CARD[action])} if moves[-1]["captures"] else set()
            moves[-1]["leftovers"] = sorted(on_table - won)
            moves[-1]["leftovers_to"] = int(after.last_capture)
        state = after
        positions.append(np.asarray(state.where).tolist())
    points = {k: np.asarray(v).tolist() for k, v in engine.points(state)._asdict().items()}
    return {"teams": [team_a, team_b], "seed": seed, "positions": positions, "moves": moves, "points": points}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("games", nargs="+")
    parser.add_argument("--out", type=Path, default=Path("replay.html"))
    args = parser.parse_args()
    games = []
    for spec in args.games:
        a, b, seed = spec.split(":")
        games.append(play(a, b, int(seed)))
    page = Path(__file__).with_name("replay_template.html").read_text(encoding="utf-8")
    args.out.write_text(page.replace("/*GAMES*/[]", json.dumps(games, separators=(",", ":"))), encoding="utf-8")
    print(f"{len(games)} games written to {args.out}")
