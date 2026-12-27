"""One match with any mix of people and computer players in the four seats.

No network code here (see server.py). A person's view holds only what the rules
let that seat know: hidden cards never leave the server before a deal is over.
Computer players get the same Observation as in training.
"""
import json
import time
from functools import partial
from pathlib import Path
from typing import NamedTuple, Optional

import jax
import numpy as np

from . import engine, replay
from .actions import ACE, ACTION_KIND, LAY
from .models import Model

_new_deal, _step, _legal = jax.jit(engine.new_deal), jax.jit(engine.step), jax.jit(engine.legal_actions)
_points = jax.jit(engine.points)


@partial(jax.jit, static_argnums=0)
def _act(act, params, key, state):
    seat = engine.current_seat(state)
    return act(params, key, engine.observe(state, seat), engine.legal_actions(state))


class Seat(NamedTuple):
    name: str
    model: Optional[Model] = None  # None for a person


class Table:
    def __init__(self, seats, seed, target=21, save_to=None):
        """target=None plays a single deal. save_to is a file for the whole match."""
        if len(seats) != 4 or all(s.model for s in seats):
            raise ValueError("a table needs four seats and at least one person")
        self.seats, self.target, self.save_to = list(seats), target, save_to
        self.started = time.strftime("%Y-%m-%d %H:%M:%S")
        self.key = jax.random.PRNGKey(seed)
        self.score, self.finished, self.reviews = [0, 0], [], {}
        self.leader = int(jax.random.randint(self._key(), (), 0, 4))
        self._deal()

    def _key(self):
        self.key, sub = jax.random.split(self.key)
        return sub

    def _deal(self):
        self.start = self.state = _new_deal(self._key(), self.leader)
        self.actions, self.moves, self.ready = [], [], set()
        self._computers()

    @property
    def deal(self):
        return len(self.finished) + (not self.deal_over)

    @property
    def deal_over(self):
        return len(self.actions) == 40

    @property
    def turn(self):
        return None if self.deal_over else (self.leader + len(self.actions)) % 4

    @property
    def winner(self):
        """Team that won, -1 for a tied single deal, None while the match goes on."""
        if not self.deal_over:
            return None
        if self.target is None:
            return -1 if self.score[0] == self.score[1] else int(np.argmax(self.score))
        won = int(engine.match_winner(np.array(self.score), self.target))
        return None if won < 0 else won

    def _computers(self):
        while self.turn is not None and self.seats[self.turn].model:
            model = self.seats[self.turn].model
            self._apply(int(_act(model.act, model.params, self._key(), self.state)))

    def _apply(self, action):
        seat, before = self.turn, self.state
        card, takes = replay.describe(action, replay.ids(before.where == engine.TABLE))
        self.state = _step(before, action)
        self.actions.append(int(action))
        table = replay.ids(self.state.where == engine.TABLE)
        captures = bool(ACTION_KIND[action] != LAY)
        move = {
            "seat": seat,
            "card": card,
            "takes": takes,
            "captures": captures,
            "ace": bool(ACTION_KIND[action] == ACE),
            "table": table,
            "scopas": np.asarray(self.state.scopas).tolist(),
            "scopa": bool((self.state.scopas != before.scopas).any()),
            "won": [int((np.asarray(self.state.where) == engine.CAPTURED + t).sum()) for t in (0, 1)],
        }
        if self.deal_over:
            on_table = set(replay.ids(before.where == engine.TABLE)) | {card}
            move["leftovers"] = sorted(on_table - set(takes) - ({card} if captures else set()))
            move["leftovers_to"] = int(self.state.last_capture)
        self.moves.append(move)
        if self.deal_over:
            self._finish_deal()

    def _finish_deal(self):
        points = {k: np.asarray(v).tolist() for k, v in _points(self.state)._asdict().items()}
        total = [sum(p[t] for p in points.values()) for t in (0, 1)]
        self.score = [s + p for s, p in zip(self.score, total)]
        where = np.asarray(self.state.where)
        self.finished.append(
            {
                "leader": self.leader,
                "hands": np.asarray(self.start.where).tolist(),  # seat that was dealt each card
                "actions": self.actions,
                "points": points,
                "total": total,
                "score": list(self.score),
                "piles": [replay.ids(where == engine.CAPTURED + t) for t in (0, 1)],
            }
        )
        if self.save_to:
            self._save()

    def _save(self):
        seats = [{"name": s.name, "model": s.model.name if s.model else None} for s in self.seats]
        data = {"started": self.started, "target": self.target, "seats": seats, "deals": self.finished}
        path = Path(self.save_to)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    # --- what people do -----------------------------------------------------

    def play(self, seat, action, t):
        """A person plays. `t` is the number of cards already played, so that a
        click sent twice cannot play two cards."""
        if seat != self.turn or t != len(self.actions):
            raise ValueError("it is not your turn")
        if not (0 <= action < len(ACTION_KIND) and bool(_legal(self.state)[action])):
            raise ValueError("that move is not legal")
        self._apply(action)
        self._computers()

    def next_deal(self, seat):
        """Deal again once every person has asked for it."""
        if not self.deal_over or self.winner is not None:
            raise ValueError("the deal is not over" if not self.deal_over else "the match is over")
        self.ready.add(seat)
        if self.ready >= {i for i, s in enumerate(self.seats) if not s.model}:
            self.leader = (self.leader + 1) % 4
            self._deal()

    def view(self, seat):
        """Everything the person in this seat may see."""
        start = np.asarray(self.start.where)
        options = []
        if seat == self.turn:
            table = replay.ids(self.state.where == engine.TABLE)
            for a in replay.ids(_legal(self.state)):
                card, takes = replay.describe(a, table)
                options.append({"action": a, "card": card, "takes": takes})
        return {
            "seat": seat,
            "seats": [{"name": s.name, "computer": bool(s.model)} for s in self.seats],
            "target": self.target,
            "deal": self.deal,
            "leader": self.leader,
            "turn": self.turn,
            "dealt": replay.ids(start == seat),
            "moves": self.moves,
            "options": options,
            "score": self.score,
            "result": self.finished[-1] if self.deal_over else None,
            "history": [d["total"] for d in self.finished],
            "ready": sorted(self.ready),
            "winner": self.winner,
        }

    def review(self, deal, seat=0):
        """Page to step through a finished deal (1 = first) with all hands open.

        For seats played by people it shows what a trained model at the table
        would have done with the same knowledge, if there is one.
        """
        if not 1 <= deal <= len(self.finished):
            raise ValueError("that deal is not finished")
        if deal not in self.reviews:
            d = self.finished[deal - 1]
            networks = [s.model for s in self.seats if s.model and s.model.is_network]
            advisor = networks[0] if networks else None
            models = [s.model or advisor for s in self.seats]
            start = engine.from_hands(np.array(d["hands"]), d["leader"])
            names = [s.name for s in self.seats]
            self.reviews[deal] = replay.record(start, d["actions"], names, models, f"Deal {deal}")
        return replay.page([self.reviews[deal]], seat)
