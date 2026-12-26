"""Baseline players.

A player is a function (key, observation, legal) -> action. It never receives
the full state, so it cannot see hidden cards. Any player can take any seat.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln

from .actions import ACE, ACTION_CARD, ACTION_KIND, ACTION_SET, LAY, SET_MASK
from .cards import DENARI, RANK, SETTEBELLO, SUIT

_KIND = jnp.asarray(ACTION_KIND)
_RANKS = jnp.asarray(RANK)
_CARD_1H = jnp.asarray(np.eye(40, dtype=bool)[ACTION_CARD])
_TAKES = jnp.asarray(SET_MASK[ACTION_SET])
_WORTH = jnp.asarray(
    np.where(SUIT == DENARI, 1 + 0.5 * RANK, 0.25 + 0.1 * RANK) + 10.0 * (np.arange(40) == SETTEBELLO)
)
_TAKES_WORTH = _TAKES @ _WORTH


def _uniform(key, mask):
    """Random index among the True entries, using a single random number."""
    count = jnp.cumsum(mask)
    return jnp.argmax(count > jax.random.randint(key, (), 0, count[-1]))


def _pick_best(key, value, legal):
    """Highest value among legal moves, ties broken at random."""
    value = jnp.where(legal, value, -jnp.inf)
    return _uniform(key, value >= value.max() - 1e-5)


def random_player(key, obs, legal):
    return _uniform(key, legal)


def _outcomes(obs):
    """For every move: value of the cards won, scopa flag, table left behind."""
    takes = jnp.where((_KIND == ACE)[:, None], obs.table, _TAKES)
    captures = _KIND != LAY
    taken_worth = jnp.where(_KIND == ACE, obs.table @ _WORTH, _TAKES_WORTH)
    worth = jnp.where(captures, taken_worth + _WORTH[ACTION_CARD], 0.0)
    left = (obs.table & ~takes) | (_CARD_1H & ~captures[:, None])
    scopa = captures & (_KIND != ACE) & ~left.any(1) & (obs.t < 39)
    return worth, captures, scopa, left


def greedy_player(key, obs, legal):
    """The 2024 shaped reward, maximised one move ahead."""
    worth, captures, scopa, left = _outcomes(obs)
    value = worth + 10.0 * scopa - 5.0 * (captures & (left.sum(1) == 1))
    return _pick_best(key, value, legal)


def scopa_risk(obs, left):
    """Chance that the next player can make scopa on each table in `left`.

    A table can only be swept (without an ace) by a card equal to its total.
    Assumes unseen cards are spread at random over the other three hands.
    """
    total = (left.astype(jnp.float32) @ _RANKS.astype(jnp.float32)).astype(jnp.int32)
    unseen_of_rank = jnp.zeros(11).at[_RANKS].add(obs.unseen)
    outs = jnp.where(total <= 10, unseen_of_rank[jnp.minimum(total, 10)], 0.0)
    n_unseen = obs.unseen.sum().astype(jnp.float32)
    n_next = 10.0 - ((obs.played_by == 1) & (jnp.arange(40) < obs.t)).sum()
    rest = n_unseen - outs

    def log_choose(n, k):
        return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)

    p_none = jnp.where(rest >= n_next, jnp.exp(log_choose(jnp.maximum(rest, n_next), n_next) - log_choose(n_unseen, n_next)), 0.0)
    possible = (total >= 2) & (total <= 10) & (obs.t < 38)  # last play never scores
    return jnp.where(possible, 1.0 - p_none, 0.0)


def careful_player(key, obs, legal):
    """Greedy, but counts cards to avoid giving the next opponent a scopa."""
    worth, _, scopa, left = _outcomes(obs)
    value = worth + 10.0 * scopa - 10.0 * scopa_risk(obs, left)
    return _pick_best(key, value, legal)
