import itertools

import jax
import numpy as np
import pytest

from scopai import engine, exam, people, ppo, think
from scopai.models import Model, from_params, load

PARAMS = ppo.init_params(jax.random.PRNGKey(3), 32)
PARAMS = PARAMS | {k: PARAMS[k] * 60 for k in ("card", "takes", "kind")}


@pytest.fixture(scope="module")
def thinker():
    try:
        return think.Thinker(PARAMS)
    except RuntimeError as error:
        pytest.skip(str(error))


@pytest.fixture(scope="module")
def questions(thinker):
    rng = np.random.default_rng(0)
    deals = itertools.islice(exam.simulated_games(thinker, rng), 12)
    made = [exam.question(thinker, d, 8 + 2 * i, i, guesses=400, playouts=60) for i, d in enumerate(deals)]
    return [q for q in made if len(q["options"]) > 1]


def test_questions_are_real_positions_without_secrets(thinker, questions):
    assert len(questions) > 8
    for q in questions:
        me = (q["leader"] + len(q["actions"])) % 4
        in_hand = {c for c, k in enumerate(q["known"]) if k == me} - {int(think.ACTION_CARD[a]) for a in q["actions"]}
        assert {int(think.ACTION_CARD[a]) for a in q["options"]} == in_hand  # hidden cards are marked -1
        assert min(q["lost"]) == 0 <= max(q["lost"]) and 1 <= sum(q["persons"]) <= 3


def test_marks(tmp_path, questions):
    file = tmp_path / "exam.json"
    file.write_text(exam.json.dumps({"questions": questions}))
    paper = exam.load(file)
    legal = np.asarray(paper.legal)
    for row, q in zip(legal, questions):
        assert set(np.flatnonzero(row)) == set(q["options"])

    def always(pick):
        def act(params, key, obs, legal_):
            same = (paper.observations.hand == obs.hand).all(1) & (paper.observations.t == obs.t)
            return jax.numpy.array([q["options"][pick(q["lost"])] for q in questions])[same.argmax()]

        return Model("known", act)

    best, worst = (exam.mark(always(f), paper) for f in (np.argmin, np.argmax))
    assert best.max() == 0
    np.testing.assert_allclose(worst, [max(q["lost"]) for q in questions], atol=1e-5)
    # A network is marked by its chances.
    thinker = think.Thinker(PARAMS)
    expected = []
    for q in questions:
        me = (q["leader"] + len(q["actions"])) % 4
        hands = np.array([(me + 1) % 4 if k < 0 else k for k in q["known"]], np.int8)
        options, chances, _ = thinker.look(hands, q["leader"], q["actions"])
        value = dict(zip(q["options"], q["lost"]))
        expected.append(sum(c * value[o] for o, c in zip(options, chances)))
    np.testing.assert_allclose(exam.mark(from_params(PARAMS, "net"), paper), expected, atol=2e-3)
    random = exam.mark(load("random"), paper)
    assert 0 < random.mean() < worst.mean()


def test_saved_games_are_read(tmp_path):
    state = engine.new_deal(jax.random.PRNGKey(0))
    deal = {"leader": 0, "hands": np.asarray(state.where).tolist(), "actions": [1, 2, 3]}
    seats = [{"name": "x", "model": None}, {"name": "AI", "model": "net"}] * 2
    (tmp_path / "a.json").write_text(exam.json.dumps({"seats": seats, "deals": [deal]}))
    [(hands, leader, actions, persons)] = exam.saved_games(tmp_path)
    assert (hands == np.asarray(state.where)).all() and persons == [True, False, True, False] and actions == [1, 2, 3]
    assert people.WEIGHTS  # used by simulated_games
