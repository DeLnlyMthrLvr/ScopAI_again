"""An exam for models: fixed positions in which the value of every move was calculated.

The mark is how many points a player gives away per decision: the value of the best
move minus the value of what it would do. 0 is perfect. Unlike whole deals this has
little luck in it. It is still coarse: with 300 positions the error is about 0.025, enough
to tell networks from simple players, not one good network from another.

The values come from think.py with many more guesses and playouts than in a game, by
one network (`judge`) that also plays on in all seats of the AI. So they are good
estimates, not the truth, and lean a little towards how that network plays.
"""
import json
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import engine, people, ppo, think

FILE = Path(__file__).with_name("exam.json")


class Exam(NamedTuple):
    questions: list  # what `build` writes
    observations: engine.Observation  # one row per question
    legal: jax.Array
    lost: jax.Array  # float32[questions, moves], points given away by each move


def saved_games(folder):
    """(hands, leader, actions, which seats have a person) of every saved deal."""
    for file in sorted(Path(folder).glob("*.json")):
        saved = json.loads(file.read_text())
        persons = [s["model"] is None for s in saved["seats"]]
        for deal in saved["deals"]:
            yield np.array(deal["hands"], np.int8), deal["leader"], deal["actions"], persons


def simulated_games(thinker, rng):
    """Endless deals between the network and simulated people in random seats."""
    while True:
        count = int(rng.integers(1, 4))
        persons = [bool(p) for p in rng.permutation([True] * count + [False] * (4 - count))]
        state = engine.new_deal(jax.random.PRNGKey(int(rng.integers(2**31))), int(rng.integers(4)))
        hands, leader, actions = np.asarray(state.where), int(state.leader), []
        while len(actions) < 40:
            options, chances, features = thinker.look(hands, leader, actions)
            if persons[(leader + len(actions)) % 4]:
                chances = people.chances(thinker._weights, features)
            chances = np.asarray(chances, float)
            actions.append(options[rng.choice(len(options), p=chances / chances.sum())])
        yield hands, leader, actions, persons


def question(thinker, deal, t, seed, guesses=40000, playouts=1500):
    """Calculate the value of every move after `t` moves of a deal."""
    hands, leader, actions, persons = deal
    seat = (leader + t) % 4
    known = think.known_to(seat, hands, actions[:t])
    moves, chances, points, deals = thinker.try_options(known, leader, actions[:t], seed, persons, guesses, playouts)
    value = points.mean(0)
    best = points[:, [int(value.argmax())]] - points
    return {
        "known": known.tolist(),
        "leader": int(leader),
        "actions": [int(a) for a in actions[:t]],
        "persons": [int(p) for p in persons],
        "options": [think.as_action(m) for m in moves],
        "lost": [round(float(v), 3) for v in best.mean(0)],
        "error": round(float(best.std(0).max() / np.sqrt(min(len(points), deals))), 3),
    }


def useful(q):
    """There is something to decide, and the calculation is sure enough to mark it."""
    return max(q["lost"]) > 0.5 and q["error"] < 0.35


def load(file=FILE):
    questions = json.loads(Path(file).read_text())["questions"]
    look = jax.jit(lambda s: (engine.observe(s, engine.current_seat(s)), engine.legal_actions(s)))
    step, rows, lost = jax.jit(engine.step), [], []
    for q in questions:
        me = (q["leader"] + len(q["actions"])) % 4
        # Hidden cards may lie anywhere: an observation does not say where they are.
        hands = np.array([(me + 1) % 4 if k < 0 else k for k in q["known"]], np.int8)
        state = engine.from_hands(hands, q["leader"])
        for a in q["actions"]:
            state = step(state, a)
        rows.append(jax.device_get(look(state)))
        row = np.zeros(rows[-1][1].shape, np.float32)
        row[q["options"]] = q["lost"]
        lost.append(row)
    observations, legal = jax.tree.map(lambda *x: jnp.stack(x), *rows)
    return Exam(questions, observations, legal, jnp.array(lost))


@jax.jit
def _network(params, exam):
    def one(obs, legal, lost):
        return jnp.exp(ppo.log_policy(params, obs, legal)) @ lost

    return jax.vmap(one)(exam.observations, exam.legal, exam.lost)


def mark(model, exam):
    """Points given away in each question, on average over what the model might play."""
    rows = exam._replace(questions=())
    if model.is_network:
        return np.asarray(_network(model.params, rows))

    def one(key, obs, legal, lost):
        return lost[model.act(None, key, obs, legal)]

    keys = jax.random.split(jax.random.PRNGKey(0), (16, len(exam.lost)))
    each = jax.vmap(jax.vmap(one), (0, None, None, None))(keys, rows.observations, rows.legal, rows.lost)
    return np.asarray(each.mean(0))


def mark_thinking(thinker, exam, seed=0):
    """The same for a player that thinks as it does in a game."""
    result = []
    for i, q in enumerate(exam.questions):
        thought = thinker.think(np.array(q["known"]), q["leader"], q["actions"], seed + i, q["persons"])
        result.append(q["lost"][q["options"].index(thought.action)])
    return np.array(result)
