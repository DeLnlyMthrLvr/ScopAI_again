"""Think before playing: guess the hidden cards, then play every move out.

1. Deal the cards that a seat cannot see at random, many times.
2. Give each guess a weight: how likely the other players would have made the plays
   that everybody saw. Computers are taken for the network, people for the model of
   people.py.
3. Draw guesses by weight and play every legal move out on them to the end of the
   deal, with the same idea of the other players.
4. Change the network's favourite only if another move is clearly better.

Everything rests on that idea being right. The slacks below are how often a player is
expected to do something else.

This needs hundreds of thousands of moves per decision, too many for the JAX engine
on a laptop, so think.c does the work. It is compiled on first use.
"""
import ctypes
import hashlib
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import people
from .actions import ACE, ACTION_CARD, ACTION_KIND, ACTION_SET, SET_MASK
from .players import _WORTH

GUESSES, PLAYOUTS = 8192, 384  # playouts are per move
AI_SLACK, PERSON_SLACK = 0.03, 0.05
FEATURES, MAX_WIDTH, MAX_MOVES = 538, 2048, 128  # as in think.c

MOVE = np.dtype([("card", np.int32), ("kind", np.int32), ("takes", np.uint64)])
_BITS = (SET_MASK * (np.uint64(1) << np.arange(40, dtype=np.uint64))).sum(1, dtype=np.uint64)
_ACTION = {(int(c), int(_BITS[s])): a for a, (c, s) in enumerate(zip(ACTION_CARD, ACTION_SET))}
_WORKERS = max(1, (os.cpu_count() or 2) - 1)  # leaves one core for the game itself


class Thought(NamedTuple):
    action: int  # the move to play
    favourite: int  # what the network would play
    gain: float  # points per deal of `action` over `favourite`, as far as the playouts tell
    error: float  # standard error of that gain


class _Net(ctypes.Structure):
    _fields_ = [("width", ctypes.c_int32)] + [
        (name, ctypes.c_void_p) for name in "w1 b1 w2 b2 w3 b3 card takes kind".split()
    ]


class _People(ctypes.Structure):
    _fields_ = [("weights", ctypes.c_void_p), ("worth", ctypes.c_void_p), ("seats", ctypes.c_int8 * 4)]


@lru_cache(1)
def _library():
    """Compile think.c once and keep the result for the next games."""
    source = Path(__file__).with_name("think.c")
    folder = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "scopai"
    mark = hashlib.sha256(source.read_bytes() + " ".join(os.uname()).encode()).hexdigest()[:16]
    target = folder / f"think-{mark}.{'dylib' if sys.platform == 'darwin' else 'so'}"
    if not target.exists():
        folder.mkdir(parents=True, exist_ok=True)
        compiler, problem = os.environ.get("CC", "cc"), ""
        for native in (["-march=native", "-mprefer-vector-width=512"], ["-mcpu=native"], []):
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as part:
                pass
            command = [compiler, "-O3", "-ffast-math", "-fPIC", "-shared", *native, "-o", part.name, str(source), "-lm"]
            try:
                done = subprocess.run(command, capture_output=True, text=True, timeout=120)
            except OSError as error:
                os.unlink(part.name)
                raise RuntimeError(f"no C compiler ({error.strerror}). On a Mac: xcode-select --install") from None
            if done.returncode == 0:
                os.replace(part.name, target)
                break
            os.unlink(part.name)
            problem = done.stderr.strip().splitlines()[-1:] or ["unknown problem"]
        else:
            raise RuntimeError(f"think.c does not compile: {problem[0]}")
    library = ctypes.CDLL(str(target))
    library.options.restype = ctypes.c_int
    return library


def _pointer(array):
    return array.ctypes.data_as(ctypes.c_void_p)


class Thinker:
    """A trained network that can think. Raises RuntimeError without a C compiler."""

    def __init__(self, params, weights=people.WEIGHTS):
        """weights: how people play, see people.py."""
        self._lib = _library()
        layers = [(np.asarray(l["w"], np.float32), np.asarray(l["b"], np.float32)) for l in params["actor"]]
        width = layers[0][0].shape[1]
        if len(layers) != 3 or layers[0][0].shape[0] != FEATURES or width > MAX_WIDTH:
            raise RuntimeError("think.c does not know this kind of network")
        arrays = [layers[0][0], layers[0][1], layers[1][0].T, layers[1][1], layers[2][0].T, layers[2][1]]
        arrays += [params[k] for k in ("card", "takes", "kind")]
        self._arrays = [np.ascontiguousarray(np.asarray(a, np.float32)) for a in arrays]  # kept alive for C
        self._net = _Net(width, *(a.ctypes.data for a in self._arrays))
        self._weights = np.array(weights, np.float32)
        self._worth = np.array(_WORTH, np.float32)
        if len(self._weights) != len(people.FEATURES):
            raise ValueError("wrong number of weights")

    def options(self, hands, leader, past):
        """Legal moves, their chances and the points so far, for given hands."""
        return self._options(hands, leader, past)[:3]

    def look(self, hands, leader, actions):
        """Legal moves, the network's chances and the features of people.py."""
        moves, chances, _, features = self._options(np.ascontiguousarray(hands, np.int8), leader, as_moves(actions))
        return [as_action(m) for m in moves], chances, features

    def _options(self, hands, leader, past):
        moves, chances, points = np.zeros(MAX_MOVES, MOVE), np.zeros(MAX_MOVES, np.float32), ctypes.c_int()
        features = np.zeros((MAX_MOVES, len(people.FEATURES)), np.float32)
        n = self._lib.options(
            ctypes.byref(self._net), _pointer(self._worth), _pointer(hands), leader, len(past), _pointer(past),
            _pointer(moves), _pointer(chances), _pointer(features), ctypes.byref(points),
        )  # fmt: skip
        return moves[:n], chances[:n], points.value, features[:n]

    def _people(self, persons):
        seats = (ctypes.c_int8 * 4)(*map(bool, persons))
        return _People(self._weights.ctypes.data, self._worth.ctypes.data, seats)

    def guess(self, pool, rng, known, leader, past, persons, count):
        """Random deals that fit what is known, int8[count, 40], and how likely each is."""
        me, slack = (leader + len(past)) % 4, np.array([PERSON_SLACK if p else AI_SLACK for p in persons], np.float32)
        net, who = ctypes.byref(self._net), ctypes.byref(self._people(persons))
        parts = [len(x) for x in np.array_split(np.arange(count), 4 * _WORKERS)]
        hands, weights = [np.zeros((n, 40), np.int8) for n in parts], [np.zeros(n) for n in parts]
        seeds = [ctypes.c_uint64(int(x)) for x in rng.integers(2**63, size=len(parts))]
        list(pool.map(
            lambda i: self._lib.guess(net, who, _pointer(known), me, leader, len(past), _pointer(past), _pointer(slack),
                                      seeds[i], parts[i], _pointer(hands[i]), _pointer(weights[i])),
            range(len(parts)),
        ))  # fmt: skip
        weight = np.concatenate(weights)
        weight = np.exp(weight - weight.max())
        return np.concatenate(hands), weight / weight.sum()

    def try_options(self, known, leader, actions, seed, persons=(False,) * 4, guesses=GUESSES, playouts=PLAYOUTS):
        """Play every legal move out on likely deals. Returns the moves, the network's
        chances, the points for the player's team as float32[playouts, moves], and how
        many different deals these playouts are worth."""
        rng = np.random.default_rng(seed)
        known, past = np.ascontiguousarray(known, np.int8), as_moves(actions)
        me, t = (leader + len(past)) % 4, len(past)
        # Where the hidden cards are makes no difference to the player's own options.
        anywhere = np.where(known < 0, (me + 1) % 4, known).astype(np.int8)
        moves, chances, _ = self.options(anywhere, leader, past)
        if len(moves) == 1:
            return moves, chances, np.zeros((1, 1), np.float32), 1.0

        with ThreadPoolExecutor(_WORKERS) as pool:  # C code runs outside Python's lock
            hands, weight = self.guess(pool, rng, known, leader, past, persons, guesses)
            picks = np.searchsorted(weight.cumsum(), (rng.random() + np.arange(playouts)) / playouts * (1 - 1e-9))
            drawn = np.array_split(hands[picks], 4 * _WORKERS)
            results = [np.zeros((len(d), len(moves)), np.float32) for d in drawn]
            net, who = ctypes.byref(self._net), ctypes.byref(self._people(persons))
            seeds = [ctypes.c_uint64(int(x)) for x in rng.integers(2**63, size=len(drawn))]
            list(pool.map(
                lambda i: self._lib.play_out(net, who, _pointer(drawn[i]), leader, t, _pointer(past), _pointer(moves),
                                             len(moves), seeds[i], len(drawn[i]), _pointer(results[i])),
                range(len(drawn)),
            ))  # fmt: skip
        return moves, chances, np.concatenate(results), float(1 / (weight**2).sum())

    def think(self, known, leader, actions, seed, persons=(False,) * 4, guesses=GUESSES, playouts=PLAYOUTS, sure=1.0):
        """Choose a move for the player to move.

        known: the seat that was dealt each card, or -1 where this player cannot know
        (see `known_to`). actions: what has been played. persons: which seats have a person.
        """
        moves, chances, points, deals = self.try_options(known, leader, actions, seed, persons, guesses, playouts)
        favourite = int(chances.argmax())
        better = points - points[:, [favourite]]
        gain = better.mean(0)
        error = better.std(0) / np.sqrt(min(len(points), deals))  # few different guesses, less certain
        gain = np.where(gain > sure * error, gain, 0.0)
        best = int(gain.argmax()) if gain.max() > 0 else favourite
        return Thought(as_action(moves[best]), as_action(moves[favourite]), float(gain[best]), float(error[best]))


def known_to(seat, hands, actions):
    """Who was dealt each card, as far as this seat knows: its own hand and played cards."""
    hands = np.asarray(hands, np.int8)
    known = np.where(hands == seat, hands, -1).astype(np.int8)
    played = ACTION_CARD[np.asarray(actions, int)]
    known[played] = hands[played]
    return known


def as_moves(actions):
    """Moves as think.c wants them. An ace takes whatever lies on the table."""
    moves, table = np.zeros(len(actions), MOVE), 0
    for move, a in zip(moves, actions):
        card, kind = int(ACTION_CARD[a]), int(ACTION_KIND[a])
        takes = table if kind == ACE else int(_BITS[ACTION_SET[a]])
        move["card"], move["kind"], move["takes"] = card, kind, takes
        table = (table & ~takes) | (0 if kind else 1 << card)
    return moves


def as_action(move):
    return _ACTION[int(move["card"]), 0 if move["kind"] == ACE else int(move["takes"])]
