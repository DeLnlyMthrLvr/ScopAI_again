"""Card numbering, shared by every module.

Card id = 10 * suit + rank - 1, the same 0-39 index as the 2024 project.
Ranks are 1 (ace) to 10 (king).
"""
import numpy as np

SUITS = ("cuori", "picche", "fiori", "denari")
DENARI = 3
NUM_CARDS = 40
NUM_PLAYERS = 4
HAND_SIZE = 10

RANK = np.arange(NUM_CARDS) % 10 + 1
SUIT = np.arange(NUM_CARDS) // 10

# Primiera value of each rank; position 0 is unused.
PRIMIERA = np.array([0, 16, 12, 13, 14, 15, 18, 21, 10, 10, 10])


def card(rank: int, suit: str) -> int:
    return 10 * SUITS.index(suit) + rank - 1


SETTEBELLO = card(7, "denari")


def name(card_id: int) -> str:
    return f"{RANK[card_id]} {SUITS[SUIT[card_id]]}"
