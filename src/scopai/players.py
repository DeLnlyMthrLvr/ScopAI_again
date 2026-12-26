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


def _risk_by_rank(obs, read_openings):
    """Chance that the next player holds a card of each rank, float[11].

    Unseen cards are assumed to be spread at random over the other three hands.
    With read_openings, a card laid in the first round is taken as a sign that
    its player holds another of the same rank. Careful players do so 96% of
    the time (measured), so it lets partners notice that they hold all four.
    """
    steps = jnp.arange(40)
    done = steps < obs.t
    unseen = jnp.zeros(11).at[_RANKS].add(obs.unseen)
    n_unseen = obs.unseen.sum().astype(jnp.float32)
    n_next = 10.0 - (done & (obs.played_by == 1)).sum()

    def log_choose(n, k):
        return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)

    def risk(outs, n):
        rest = n - outs
        p_none = jnp.exp(log_choose(jnp.maximum(rest, n_next), n_next) - log_choose(n, n_next))
        return jnp.where(outs > 0, 1.0 - jnp.where(rest >= n_next, p_none, 0.0), 0.0)

    base = risk(unseen, n_unseen)
    if not read_openings:
        return base

    rank_played = jnp.where(done, _RANKS[obs.played], 0)
    laid = ~obs.taken.any(1) & (rank_played > 1)
    # times each relative seat has played each rank, and its first-round lays
    count = jnp.zeros((4, 11)).at[obs.played_by, rank_played].add(done)
    opened = jnp.zeros((4, 11), bool).at[obs.played_by, rank_played].max(laid & (steps < 4))
    holds_another = opened & (count == 1) & (unseen > 0)

    elsewhere = holds_another[2] | holds_another[3]  # partner or previous player
    informed = jnp.where(elsewhere, risk(jnp.maximum(unseen - 1, 0), n_unseen), base)
    return jnp.where(holds_another[1], 1.0, informed)


def scopa_risk(obs, left, read_openings=False):
    """Chance that the next player can make scopa on each table in `left`.

    A table can only be swept (without an ace) by a card equal to its total.
    """
    total = (left.astype(jnp.float32) @ _RANKS.astype(jnp.float32)).astype(jnp.int32)
    risk = _risk_by_rank(obs, read_openings)[jnp.minimum(total, 10)]
    possible = (total >= 2) & (total <= 10) & (obs.t < 38)  # last play never scores
    return jnp.where(possible, risk, 0.0)


def make_careful_player(ace_cost=0.0, read_openings=False):
    """Greedy, but counts cards to avoid giving the next opponent a scopa.

    ace_cost is what spending an ace is worth, so that aces are saved.
    """

    def player(key, obs, legal):
        worth, _, scopa, left = _outcomes(obs)
        value = worth + 10.0 * scopa - 10.0 * scopa_risk(obs, left, read_openings)
        return _pick_best(key, value - ace_cost * (_KIND == ACE), legal)

    return player


careful_player = make_careful_player()
