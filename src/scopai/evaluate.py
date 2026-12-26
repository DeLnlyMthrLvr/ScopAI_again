"""Compare players. Any mix of four players can share a table."""
from functools import partial

import jax
import jax.numpy as jnp

from . import engine


def play_deal(key, state, players):
    """Play a whole deal; players[i] sits in seat i.

    Returns the final state and the 40 moves.
    """
    unique = list(dict.fromkeys(players))
    who = jnp.array([unique.index(p) for p in players])

    def turn(state, key):
        seat = engine.current_seat(state)
        obs, legal = engine.observe(state, seat), engine.legal_actions(state)
        action = jax.lax.switch(who[seat], unique, key, obs, legal)
        return engine.step(state, action), action

    return jax.lax.scan(turn, state, jax.random.split(key, engine.DEAL_LENGTH))


@partial(jax.jit, static_argnums=(1, 2, 3))
def compare(key, team_a, team_b, deals):
    """Points per deal of team_a minus team_b, as (mean, standard error).

    team_a and team_b are (player, partner). Every deal is played twice with
    the teams swapped, which removes most of the luck of the cards.
    """
    a1, a2 = team_a
    b1, b2 = team_b

    def pair(key):
        k_deal, k1, k2 = jax.random.split(key, 3)
        start = engine.new_deal(k_deal)
        first, _ = play_deal(k1, start, (a1, b1, a2, b2))
        second, _ = play_deal(k2, start, (b1, a1, b2, a2))
        x, y = engine.points(first).total, engine.points(second).total
        return ((x[0] - x[1]) + (y[1] - y[0])) / 2

    diff = jax.lax.map(pair, jax.random.split(key, deals), batch_size=512)
    return diff.mean(), diff.std() / jnp.sqrt(deals)
