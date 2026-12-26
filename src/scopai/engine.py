"""One deal of scopone scientifico in JAX. Works under jit and vmap.

Seats 0 and 2 are team 0, seats 1 and 3 are team 1.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .actions import ACE, ACTION_CARD, ACTION_KIND, ACTION_SET, LAY, SET_MASK
from .actions import legal_actions as _legal
from .cards import DENARI, NUM_CARDS, PRIMIERA, RANK, SETTEBELLO, SUIT

TABLE = 4  # values of State.where: 0-3 = in that seat's hand
CAPTURED = 5  # 5 = captured by team 0, 6 = captured by team 1
DEAL_LENGTH = NUM_CARDS

_CARD = jnp.asarray(ACTION_CARD)
_KIND = jnp.asarray(ACTION_KIND)
_TAKES = jnp.asarray(SET_MASK)
_SET = jnp.asarray(ACTION_SET)


class State(NamedTuple):
    where: jax.Array  # int8[40], location of each card
    leader: jax.Array  # seat that plays first
    t: jax.Array  # cards played so far
    scopas: jax.Array  # int32[2], per team
    last_capture: jax.Array  # team that captured last, -1 if none
    played: jax.Array  # int8[40], card played at each step, -1 if not yet
    taken: jax.Array  # bool[40, 40], table cards captured at each step


def valid_deal(where):
    """House rule: every player needs a figure (8, 9, 10) and a denari card,
    and nobody may hold all four cards of one rank. Otherwise cards are redealt.
    """
    held = where[None] == jnp.arange(4)[:, None]  # bool[seat, card]
    figure = (held & (jnp.asarray(RANK) >= 8)).any(1)
    denari = (held & (jnp.asarray(SUIT) == DENARI)).any(1)
    four = held.reshape(4, 4, 10).all(1).any(1)  # axes: seat, suit, rank
    return (figure & denari & ~four).all()


def new_deal(key, leader=0) -> State:
    """Shuffle and deal, redealing until the hands are valid."""
    seats = jnp.arange(NUM_CARDS, dtype=jnp.int8) % 4

    def deal(key):
        key, sub = jax.random.split(key)
        return key, jax.random.permutation(sub, seats)

    _, where = jax.lax.while_loop(lambda c: ~valid_deal(c[1]), lambda c: deal(c[0]), deal(key))
    return from_hands(where, leader)


def from_hands(where, leader=0) -> State:
    return State(
        where=jnp.asarray(where, jnp.int8),
        leader=jnp.asarray(leader, jnp.int32),
        t=jnp.int32(0),
        scopas=jnp.zeros(2, jnp.int32),
        last_capture=jnp.int32(-1),
        played=jnp.full(DEAL_LENGTH, -1, jnp.int8),
        taken=jnp.zeros((DEAL_LENGTH, NUM_CARDS), bool),
    )


def current_seat(state):
    return (state.leader + state.t) % 4


def is_done(state):
    return state.t >= DEAL_LENGTH


def legal_actions(state):
    return _legal(state.where == current_seat(state), state.where == TABLE)


def step(state: State, action) -> State:
    """Play a legal move. Legality is the caller's job (see legal_actions)."""
    team = current_seat(state) % 2
    card, kind = _CARD[action], _KIND[action]
    table = state.where == TABLE
    last_play = state.t == DEAL_LENGTH - 1

    taken = jnp.where(kind == ACE, table, _TAKES[_SET[action]])
    captures = kind != LAY  # an ace always captures, at least itself
    pile = (CAPTURED + team).astype(jnp.int8)

    where = jnp.where(taken, pile, state.where)
    where = where.at[card].set(jnp.where(captures, pile, TABLE).astype(jnp.int8))

    swept = captures & (kind != ACE) & ~(where == TABLE).any() & ~last_play
    last_capture = jnp.where(captures, team, state.last_capture)

    # After the last play, cards left on the table go to the last team to capture.
    leftovers = (where == TABLE) & last_play
    where = jnp.where(leftovers, (CAPTURED + last_capture).astype(jnp.int8), where)

    return State(
        where=where,
        leader=state.leader,
        t=state.t + 1,
        scopas=state.scopas.at[team].add(swept.astype(jnp.int32)),
        last_capture=last_capture,
        played=state.played.at[state.t].set(card.astype(jnp.int8)),
        taken=state.taken.at[state.t].set(taken),
    )


class Points(NamedTuple):
    """Points of a finished deal, int32[2] each, one entry per team."""

    scopas: jax.Array
    cards: jax.Array
    denari: jax.Array
    settebello: jax.Array
    primiera: jax.Array
    napola: jax.Array

    @property
    def total(self):
        return sum(self)


def _primiera(pile):
    values = jnp.where(pile, jnp.asarray(PRIMIERA)[RANK], 0).reshape(4, 10).max(1)
    return jnp.where((values > 0).all(), values.sum(), 0)  # needs all four suits


def _napola(pile):
    run = jnp.cumprod(pile[10 * DENARI :].astype(jnp.int32)).sum()  # A, 2, 3, ...
    return jnp.where(run >= 3, run, 0)


def points(state: State) -> Points:
    piles = jnp.stack([state.where == CAPTURED, state.where == CAPTURED + 1])

    def majority(x):  # one point to the higher side, none on a tie
        return (x > x[::-1]).astype(jnp.int32)

    return Points(
        scopas=state.scopas,
        cards=majority(piles.sum(1)),
        denari=majority((piles & (jnp.asarray(SUIT) == DENARI)).sum(1)),
        settebello=piles[:, SETTEBELLO].astype(jnp.int32),
        primiera=majority(jax.vmap(_primiera)(piles)),
        napola=jax.vmap(_napola)(piles),
    )


def match_winner(score, target=21, margin=2):
    """0 or 1 once a team has won the match, otherwise -1."""
    over = (jnp.max(score) >= target) & (jnp.abs(score[0] - score[1]) >= margin)
    return jnp.where(over, jnp.argmax(score), -1)


class Observation(NamedTuple):
    """Everything one seat may know. Seats and teams are relative to the viewer:
    seat 0 = me, 1 = next player, 2 = my partner, 3 = previous player;
    team 0 = us, 1 = them.
    """

    hand: jax.Array  # bool[40]
    table: jax.Array  # bool[40]
    captured: jax.Array  # bool[2, 40]
    unseen: jax.Array  # bool[40], cards in the other three hands
    scopas: jax.Array  # int32[2]
    last_capture: jax.Array  # 0, 1 or -1
    t: jax.Array
    played: jax.Array  # int8[40], -1 = not yet played
    played_by: jax.Array  # int32[40], relative seat at each step
    taken: jax.Array  # bool[40, 40]


def observe(state: State, seat) -> Observation:
    team = seat % 2
    order = jnp.array([team, 1 - team])
    return Observation(
        hand=state.where == seat,
        table=state.where == TABLE,
        captured=jnp.stack([state.where == CAPTURED + team, state.where == CAPTURED + 1 - team]),
        unseen=(state.where < TABLE) & (state.where != seat),
        scopas=state.scopas[order],
        last_capture=jnp.where(state.last_capture < 0, -1, (state.last_capture != team).astype(jnp.int32)),
        t=state.t,
        played=state.played,
        played_by=(state.leader + jnp.arange(DEAL_LENGTH) - seat) % 4,
        taken=state.taken,
    )
