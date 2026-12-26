"""Slow, plain-Python scopone used only to cross-check the JAX engine.

Written straight from the house rules, sharing no logic with src/scopai.
Cards are (rank, suit) tuples; suit "d" is denari.
"""
from itertools import combinations

SUITS = "cpfd"
PRIME = {7: 21, 6: 18, 1: 16, 5: 15, 4: 14, 3: 13, 2: 12, 8: 10, 9: 10, 10: 10}


def to_card(i):
    return (i % 10 + 1, SUITS[i // 10])


class Deal:
    def __init__(self, hands, leader):
        self.hands = [set(h) for h in hands]
        self.table, self.piles = set(), [set(), set()]
        self.scopas, self.last, self.seat, self.n = [0, 0], None, leader, 0

    def legal(self):
        moves = set()
        for card in self.hands[self.seat]:
            rank = card[0]
            if rank == 1:
                moves.add((card, frozenset(self.table)))
                continue
            options = [frozenset([c]) for c in self.table if c[0] == rank]
            if not options:
                for n in range(2, len(self.table) + 1):
                    for combo in combinations(self.table, n):
                        if sum(c[0] for c in combo) == rank:
                            options.append(frozenset(combo))
            moves |= {(card, o) for o in options or [frozenset()]}
        return moves

    def play(self, card, taken):
        team = self.seat % 2
        self.hands[self.seat].remove(card)
        self.n += 1
        if taken or card[0] == 1:
            self.table -= taken
            self.piles[team] |= taken | {card}
            self.last = team
            if not self.table and card[0] != 1 and self.n < 40:
                self.scopas[team] += 1
        else:
            self.table.add(card)
        if self.n == 40:
            self.piles[self.last] |= self.table
            self.table = set()
        self.seat = (self.seat + 1) % 4

    def score(self):
        total = list(self.scopas)
        prime = []
        for team, pile in enumerate(self.piles):
            denari = {r for r, s in pile if s == "d"}
            total[team] += len(pile) > 20
            total[team] += len(denari) > 5
            total[team] += 7 in denari
            run = 0
            while run + 1 in denari:
                run += 1
            total[team] += run if run >= 3 else 0
            best = [max((PRIME[r] for r, s in pile if s == suit), default=None) for suit in SUITS]
            prime.append(0 if None in best else sum(best))
        if prime[0] != prime[1]:
            total[prime.index(max(prime))] += 1
        return total
