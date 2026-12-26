"""Fixed table of every possible move.

A move is a card plus what it captures, so the player chooses between
captures. Aces never lie on the table, so no capture set contains one.
"""
from itertools import combinations

import jax.numpy as jnp
import numpy as np

from .cards import NUM_CARDS, RANK

LAY, SINGLE, SUM, ACE = range(4)


def _capture_sets():
    sets = [((), 0)]  # set 0 is empty: used by LAY and ACE moves
    on_table = [c for c in range(NUM_CARDS) if RANK[c] != 1]
    sets += [((c,), int(RANK[c])) for c in on_table]
    for size in range(2, 5):  # 2+2+2+3 = 9 is legal, five cards need 2+2+2+2+3 = 11
        for combo in combinations([c for c in on_table if RANK[c] < 9], size):
            total = int(RANK[list(combo)].sum())
            if total <= 10:
                sets.append((combo, total))
    return sets


_SETS = _capture_sets()
NUM_SETS = len(_SETS)
SET_RANK = np.array([r for _, r in _SETS])
SET_SIZE = np.array([len(s) for s, _ in _SETS])
SET_MASK = np.zeros((NUM_SETS, NUM_CARDS), dtype=bool)
for _i, (_s, _) in enumerate(_SETS):
    SET_MASK[_i, list(_s)] = True


def _moves():
    moves = []
    for c in range(NUM_CARDS):
        if RANK[c] == 1:
            moves.append((c, 0, ACE))
            continue
        moves.append((c, 0, LAY))
        for s in np.flatnonzero(SET_RANK == RANK[c]):
            if SET_SIZE[s] == 1 and not SET_MASK[s, c]:
                moves.append((c, s, SINGLE))
            elif SET_SIZE[s] > 1:
                moves.append((c, s, SUM))
    return np.array(moves)


ACTION_CARD, ACTION_SET, ACTION_KIND = _moves().T
NUM_ACTIONS = len(ACTION_CARD)

_SET_MASK_F = jnp.asarray(SET_MASK, jnp.float32)  # float: much faster matmul
_RANK_OF_SET = jnp.asarray(np.eye(11, dtype=bool)[SET_RANK] & (SET_SIZE > 0)[:, None])
_CARD_RANK = jnp.asarray(np.eye(11, dtype=bool)[RANK])


def legal_actions(hand, table):
    """Boolean mask over all moves, for one hand and table (bool[40] each)."""
    available = _SET_MASK_F @ (~table).astype(jnp.float32) == 0
    can_capture = (available[:, None] & _RANK_OF_SET).any(0)
    has_single = (table[:, None] & _CARD_RANK).any(0)
    rank = jnp.asarray(RANK)[ACTION_CARD]
    ok = jnp.select(
        [ACTION_KIND == LAY, ACTION_KIND == SINGLE, ACTION_KIND == SUM],
        [
            ~can_capture[rank],  # capturing is mandatory
            available[ACTION_SET],
            available[ACTION_SET] & ~has_single[rank],  # equal card comes first
        ],
        True,  # an ace can always be played
    )
    return ok & hand[ACTION_CARD]
