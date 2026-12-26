from math import comb

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scopai import engine
from scopai.cards import RANK
from scopai.evaluate import compare
from scopai.players import careful_player, greedy_player, random_player, scopa_risk


@pytest.mark.parametrize("copies", [1, 2, 3, 4])
def test_opening_scopa_risk(copies):
    """Risk of leading a rank held 1 to 4 times, against the exact formula."""
    rest = [c for c in range(40) if RANK[c] != 5]
    fives = [c for c in range(40) if RANK[c] == 5]
    hand = fives[:copies] + rest[: 10 - copies]
    where = np.full(40, -1)
    where[hand] = 0
    where[where == -1] = np.repeat([1, 2, 3], 10)
    obs = engine.observe(engine.from_hands(where), 0)
    left = jnp.zeros((1, 40), bool).at[0, fives[0]].set(True)
    exact = 1 - comb(30 - (4 - copies), 10) / comb(30, 10)
    assert scopa_risk(obs, left)[0] == pytest.approx(exact, abs=1e-3)


def test_baselines_are_ordered():
    key = jax.random.PRNGKey(0)
    for better, worse in [(greedy_player, random_player), (careful_player, greedy_player)]:
        mean, se = compare(key, (better, better), (worse, worse), 1024)
        assert mean > 3 * se


def test_player_against_itself_is_even():
    mean, se = compare(jax.random.PRNGKey(1), (greedy_player,) * 2, (greedy_player,) * 2, 1024)
    assert abs(mean) < 4 * se
