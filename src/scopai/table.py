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

from . import engine, ppo, replay, think
from .actions import ACE, ACTION_KIND, LAY
from .models import Model
from .version import version

_new_deal, _step, _legal = jax.jit(engine.new_deal), jax.jit(engine.step), jax.jit(engine.legal_actions)
_points, _observe, _log_policy = jax.jit(engine.points), jax.jit(engine.observe), jax.jit(ppo.log_policy)


@partial(jax.jit, static_argnums=0)
def _act(act, params, key, state):
    seat = engine.current_seat(state)
    return act(params, key, engine.observe(state, seat), engine.legal_actions(state))


class Seat(NamedTuple):
    name: str
    model: Optional[Model] = None  # None for a person
    thinker: Optional[think.Thinker] = None  # set for a computer that thinks before it plays


class Table:
    def __init__(self, seats, seed, target=21, save_to=None, advisor=None):
        """target=None plays a single deal. save_to is a file for the whole match.
        advisor is a trained model that gives an opinion in dev mode; by default
        the first one at the table."""
        if len(seats) != 4 or all(s.model for s in seats):
            raise ValueError("a table needs four seats and at least one person")
        self.seats, self.target, self.save_to = list(seats), target, save_to
        self.started = time.strftime("%Y-%m-%d %H:%M:%S")
        self.key = jax.random.PRNGKey(seed)
        self.score, self.finished, self.reviews, self.flags = [0, 0], [], {}, []
        self.ended = None  # why the match was stopped before its end
        networks = [s.model for s in self.seats if s.model and s.model.is_network]
        self.advisor = networks[0] if networks else advisor
        self._advice = (None, None)
        self.leader = int(jax.random.randint(self._key(), (), 0, 4))
        self._deal()

    def _key(self):
        self.key, sub = jax.random.split(self.key)
        return sub

    def _deal(self):
        self.start = self.state = _new_deal(self._key(), self.leader)
        self.actions, self.moves, self.ready, self.thoughts, self.advised = [], [], set(), {}, []
        self._play_on()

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

    def _play_on(self):
        """Play until a person has something to decide: the computers' cards, and in
        the last round a person's only card, unless it can capture in several ways.
        Also stops for a computer that has to think, see `thinking`."""
        while not self.deal_over:
            if self.thinking is not None:
                return
            if self.seats[self.turn].model:
                self._apply(self._quick_move())
                continue
            legal = replay.ids(_legal(self.state))
            if len(self.actions) < 36 or len(legal) > 1:
                return
            self._apply(legal[0])
            self.moves[-1]["auto"] = True

    def _quick_move(self):
        model = self.seats[self.turn].model
        return int(_act(model.act, model.params, self._key(), self.state))

    @property
    def thinking(self):
        """Seat of the computer that has to think now, or None. At the opening nothing
        has been seen yet, so the network just plays."""
        if self.deal_over or not self.actions or not self.seats[self.turn].thinker:
            return None
        return self.turn if len(replay.ids(_legal(self.state))) > 1 else None

    def question(self):
        """What the thinking computer has to answer: (mark, function without arguments).
        The function is slow and touches nothing of the table, so it can run elsewhere.
        It gets the cards as this seat knows them; the real ones stay here."""
        seat, actions = self.thinking, list(self.actions)
        known = think.known_to(seat, self.start.where, actions)
        persons = [not s.model for s in self.seats]
        seed = int(jax.random.randint(self._key(), (), 0, 2**31 - 1))
        mark = (len(self.finished), len(actions))
        return mark, partial(self.seats[seat].thinker.think, known, self.leader, actions, seed, persons)

    def answer(self, mark, thought):
        """Play what came out of `question`. None: thinking failed, play without it."""
        if self.thinking is None or mark != (len(self.finished), len(self.actions)):
            return
        if thought and thought.action != thought.favourite:
            table = replay.ids(self.state.where == engine.TABLE)
            self.thoughts[len(self.actions) + 1] = {
                "instead_of": replay.describe(thought.favourite, table),
                "gain": round(thought.gain, 2),
                "error": round(thought.error, 2),
            }
        self._apply(thought.action if thought else self._quick_move())
        self._play_on()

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
                "advised": self.advised,  # moves that people made with suggestions on screen
                "thoughts": self.thoughts,  # move number: where thinking changed the network's choice
            }
        )
        if self.save_to:
            self._save()

    def _save(self):
        seats = [
            {"name": s.name, "model": s.model.name if s.model else None, "thinks": bool(s.thinker)} for s in self.seats
        ]
        data = {"started": self.started, "version": version(), "target": self.target}
        data |= {"seats": seats, "deals": self.finished}
        data["flags"] = self.flags
        if self.ended:
            data["ended"] = self.ended
        path = Path(self.save_to)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")  # so that nobody ever reads half a file
        part.write_text(json.dumps(data), encoding="utf-8")
        part.replace(path)

    def stop(self, reason):
        """End the match here, with the score as it stands."""
        self.ended = reason
        if self.save_to and self.finished:
            self._save()

    # --- what people do -----------------------------------------------------

    def play(self, seat, action, t, advised=False):
        """A person plays. `t` is the number of cards already played, so that a
        click sent twice cannot play two cards. `advised`: suggestions were on screen."""
        if seat != self.turn or t != len(self.actions):
            raise ValueError("it is not your turn")
        if not (0 <= action < len(ACTION_KIND) and bool(_legal(self.state)[action])):
            raise ValueError("that move is not legal")
        if advised:
            self.advised.append(t + 1)
        self._apply(action)
        self._play_on()

    def next_deal(self, seat):
        """Deal again once every person has asked for it."""
        if not self.deal_over or self.winner is not None:
            raise ValueError("the deal is not over" if not self.deal_over else "the match is over")
        self.ready.add(seat)
        if self.ready >= set(self.people):
            self.leader = (self.leader + 1) % 4
            self._deal()

    @property
    def people(self):
        return [i for i, s in enumerate(self.seats) if not s.model]

    def _chances(self):
        """What the advisor would do for the player to move, from that seat's own knowledge."""
        if self.advisor is None or not self.advisor.is_network:
            return None
        if self._advice[0] != (len(self.finished), len(self.actions)):
            legal = _legal(self.state)
            chances = np.exp(np.asarray(_log_policy(self.advisor.params, _observe(self.state, self.turn), legal)))
            self._advice = (len(self.finished), len(self.actions)), chances
        return self._advice[1]

    def advice(self, seat):
        """How likely the advisor is to choose each legal move, when it is this
        seat's turn. It knows only what this seat knows, so it is safe with other
        people at the table."""
        if seat != self.turn or self._chances() is None:
            return {}
        return {a: round(float(self._chances()[a]), 3) for a in replay.ids(_legal(self.state))}

    def aids(self, seat):
        """Open hands, for testing the AI. None if another person is at the table,
        because it would be cheating."""
        if self.people != [seat]:
            return None
        where = np.asarray(self.state.where)
        return {"hands": [replay.ids(where == s) for s in range(4)]}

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

    def review(self, deal, with_model=False):
        """A finished deal (1 = first) as data, with all hands open: see replay.record.

        with_model adds the chances the models gave to each move. For seats played
        by people that is what the advisor would have done with the same knowledge.
        """
        if not 1 <= deal <= len(self.finished):
            raise ValueError("that deal is not finished")
        if (deal, with_model) not in self.reviews:
            d = self.finished[deal - 1]
            models = [s.model or self.advisor for s in self.seats] if with_model else (None,) * 4
            start = engine.from_hands(np.array(d["hands"]), d["leader"])
            names = [s.name for s in self.seats]
            self.reviews[deal, with_model] = replay.record(start, d["actions"], names, models, f"Deal {deal}")
            if with_model:
                self.reviews[deal, with_model]["thoughts"] = d["thoughts"]
        return self.reviews[deal, with_model]

    def flag(self, seat, deal, move, note=""):
        """Mark a move of a finished deal as strange. Kept in the saved match."""
        if not (1 <= deal <= len(self.finished) and 1 <= move <= 40):
            raise ValueError("there is no such move")
        self.flags = [f for f in self.flags if (f["deal"], f["move"]) != (deal, move)]
        self.flags.append({"deal": deal, "move": move, "note": str(note)[:300], "by": self.seats[seat].name})
        if self.save_to:
            self._save()
