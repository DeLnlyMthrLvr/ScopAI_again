from math import comb

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scopai import engine
from scopai.actions import ACTION_CARD, ACTION_KIND, LAY
from scopai.cards import RANK, card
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


def test_partners_recognise_a_shared_four_of_a_kind():
    """Partner opens with a 5 and I hold two: we own all four, so a lone 5 is safe."""
    where = np.full(40, -1)
    where[[card(5, "cuori"), card(5, "picche"), card(2, "cuori"), card(3, "cuori")]] = 0
    where[[card(5, "fiori"), card(5, "denari")]] = 2
    free = np.flatnonzero(where == -1)
    where[free] = np.repeat([0, 1, 2, 3], [6, 10, 8, 10])
    s = engine.from_hands(where, leader=2)

    def lay(s, c):
        a = np.flatnonzero((ACTION_CARD == c) & (ACTION_KIND == LAY))[0]
        assert engine.legal_actions(s)[a]
        return engine.step(s, int(a))

    s = lay(s, card(5, "fiori"))
    other = next(c for c in np.flatnonzero(where == 3) if RANK[c] not in (1, 5))
    s = lay(s, other)
    obs = engine.observe(s, 0)
    lone_five = jnp.zeros((1, 40), bool).at[0, card(5, "fiori")].set(True)
    assert scopa_risk(obs, lone_five)[0] > 0.2
    assert scopa_risk(obs, lone_five, read_openings=True)[0] == 0
