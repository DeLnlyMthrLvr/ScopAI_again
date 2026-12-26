"""The last-two-tricks game, where play can be checked exactly."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scopai import endgame, engine, ppo
from scopai.cards import SUITS, card
from scopai.evaluate import play_deal
from scopai.players import careful_player

REMAINING = [card(r, "cuori") for r in (4, 7, 10)] + [card(r, "picche") for r in (4, 5)]
REMAINING += [card(5, "fiori"), card(7, "fiori"), card(4, "denari")]
TABLE = [card(10, "fiori"), card(9, "denari")]
TEAM0 = [card(r, s) for s in SUITS for r in (1, 2, 3)] + [card(7, "denari")]


@pytest.fixture(scope="module")
def public():
    return endgame.endgame_state(REMAINING, TABLE, TEAM0)


@pytest.fixture(scope="module")
def tree(public):
    return endgame.build_tree(public)


def test_solution_cannot_be_exploited(tree):
    uniform = endgame.report(tree, endgame.uniform_policy(tree))
    solved = endgame.report(tree, endgame.solve(tree, 200))
    assert uniform.single_gain > 0.5
    assert 0 <= solved.single_gain + 1e-9 < 0.005


def test_exact_value_matches_simulation(tree, public):
    """Value of random play: computed on the tree, and by playing 20,000 deals."""
    exact = endgame.value(tree, endgame.uniform_policy(tree))
    start = endgame.random_deal(public, endgame.all_deals(REMAINING))

    def simulate(key):
        k0, k1 = jax.random.split(key)

        def turn(s, k):
            legal = engine.legal_actions(s)
            return engine.step(s, jax.random.categorical(k, jnp.where(legal, 0.0, -jnp.inf))), None

        total = engine.points(jax.lax.scan(turn, start(k0), jax.random.split(k1, 8))[0]).total
        return total[0] - total[1]

    x = np.asarray(jax.lax.map(simulate, jax.random.split(jax.random.PRNGKey(0), 20000), batch_size=1000))
    assert abs(x.mean() - exact) < 4 * x.std() / len(x) ** 0.5


def test_policy_extraction(tree):
    policy = endgame.policy_of(tree, lambda obs, legal: legal / legal.sum())
    for p, q in zip(policy, endgame.uniform_policy(tree)):
        np.testing.assert_allclose(p, q, atol=1e-6)


def test_ppo_learns_the_endgame(tree, public):
    start = endgame.random_deal(public, endgame.all_deals(REMAINING))
    params = ppo.train(jax.random.PRNGKey(0), start, ppo.Config(envs=256, steps=8, width=64), 40)
    policy = endgame.policy_of(tree, lambda o, l: jnp.exp(ppo.log_policy(params, o, l)))
    assert endgame.report(tree, policy).single_gain < 0.15  # random play: 0.96


def test_network_never_plays_an_illegal_move():
    """Runs a full deal with an untrained network against the baseline."""
    net = ppo.make_player(ppo.init_params(jax.random.PRNGKey(0), 32))
    start = engine.new_deal(jax.random.PRNGKey(1))
    _, moves = play_deal(jax.random.PRNGKey(2), start, (net, careful_player, net, careful_player))
    s = start
    for a in np.asarray(moves):
        assert engine.legal_actions(s)[a]
        s = engine.step(s, int(a))
    assert int(engine.points(s).cards.sum()) <= 1 and engine.is_done(s)
