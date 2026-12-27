import json

import jax
import numpy as np
import pytest

from scopai import engine, people, ppo, think
from scopai.actions import ACE, ACTION_CARD, ACTION_KIND

PARAMS = ppo.init_params(jax.random.PRNGKey(3), 32)


@pytest.fixture(scope="module")
def thinker():
    try:
        return think.Thinker(PARAMS)
    except RuntimeError as error:
        pytest.skip(str(error))


def play(thinker, seed, weights):
    """A deal in which everybody plays like people with these weights."""
    rng = np.random.default_rng(seed)
    hands, actions = np.asarray(engine.new_deal(jax.random.PRNGKey(seed)).where), []
    while len(actions) < 40:
        options, _, x = thinker.look(hands, 0, actions)
        actions.append(options[rng.choice(len(options), p=people.chances(weights, x))])
    return hands, actions


def test_features_agree_with_the_careful_player(thinker):
    from scopai.players import _outcomes, scopa_risk

    @jax.jit
    def careful(state):
        obs = engine.observe(state, engine.current_seat(state))
        worth, _, scopa, left = _outcomes(obs)
        return worth, scopa, scopa_risk(obs, left)

    step = jax.jit(engine.step)
    for seed in range(4):
        hands, actions = play(thinker, seed, people.WEIGHTS)
        state = engine.from_hands(hands, 0)
        for t, action in enumerate(actions):
            options, chances, x = thinker.look(hands, 0, actions[:t])
            worth, scopa, risk = (np.asarray(v)[options] for v in careful(state))
            np.testing.assert_allclose(x[:, 1], worth / 5 + 2 * scopa, atol=1e-4)
            np.testing.assert_allclose(x[:, 2], risk, atol=1e-4)
            np.testing.assert_allclose(x[:, 0], np.log(np.maximum(chances, 1e-4)), atol=1e-3)
            assert (x[:, 5] == scopa).all() and (x[:, 6] == (ACTION_KIND[options] == ACE)).all()
            np.testing.assert_allclose(x[:, 12], (ACTION_CARD[options] % 10 + 1) / 10, atol=1e-6)
            state = step(state, action)


def test_fit_finds_the_weights_back(thinker, tmp_path):
    truth = np.array(people.WEIGHTS)
    for i in range(12):
        deals = []
        for j in range(6):
            hands, actions = play(thinker, 100 * i + j, truth)
            deals.append({"leader": 0, "hands": hands.tolist(), "actions": list(map(int, actions)), "advised": []})
        seats = [{"name": str(s), "model": None if s % 2 == 0 else "net"} for s in range(4)]
        (tmp_path / f"{i}.json").write_text(json.dumps({"seats": seats, "deals": deals}))
    matches = people.decisions(thinker, tmp_path)
    choices = [c for m in matches for c in m]
    assert len(matches) == 12 and len(choices) > 1000  # only seats 0 and 2 are people
    saved = json.loads((tmp_path / "0.json").read_text())
    saved["deals"][0]["advised"] = list(range(1, 41))  # suggestions on during the whole deal
    (tmp_path / "0.json").write_text(json.dumps(saved))
    assert len(people.decisions(thinker, tmp_path)[0]) < len(matches[0])
    found = people.fit(choices)
    big = np.abs(truth) > 0.8
    assert (np.sign(found[big]) == np.sign(truth[big])).all()
    fresh = [c for m in matches[:3] for c in m]
    without = people.fit([c for m in matches[3:] for c in m])
    assert people.fit_score(without, fresh) > 0.97 * people.fit_score(truth, fresh)
    people.save(tmp_path / "people.json", found, len(choices))
    np.testing.assert_allclose(people.load(tmp_path / "people.json"), found, atol=1e-4)
    assert people.load(tmp_path / "nothing.json") == people.WEIGHTS


def test_reads_people_differently_from_computers(thinker):
    """Somebody who always plays the highest card cannot hold a higher one."""
    from concurrent.futures import ThreadPoolExecutor

    weights = np.zeros(len(people.FEATURES))
    weights[people.FEATURES.index("high card")] = 60
    who = think.Thinker(PARAMS, weights)
    hands, actions = play(who, 7, weights)
    past, known = think.as_moves(actions[:12]), think.known_to(0, hands, actions[:12])
    lowest = [min(ACTION_CARD[a] % 10 for a in actions[s:12:4]) for s in range(4)]
    higher = {}
    for person in (True, False):
        with ThreadPoolExecutor(2) as pool:
            guesses, weight = who.guess(pool, np.random.default_rng(0), known, 0, past, [False] + [person] * 3, 20000)
        hidden = known < 0
        too_high = (np.arange(40) % 10 > np.array(lowest)[guesses]) & hidden
        higher[person] = float(weight @ too_high.sum(1))
    assert higher[True] < 0.5 * higher[False]
