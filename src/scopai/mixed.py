"""Tables with different kinds of players, for training and for measuring.

Every seat has the network in training (LEARNER), a fixed network (RIVAL) or a
simulated person (PERSON, see people.py). The network is not told who sits where;
the critic, which exists only in training, is.
"""
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import engine, people, ppo
from .actions import ACE, ACTION_CARD, ACTION_KIND, LAY
from .cards import DENARI, RANK, SETTEBELLO, SUIT
from .players import _outcomes, scopa_risk

LEARNER, RIVAL, PERSON = range(3)
# How often each table is played in training. Teams and seats are drawn at random.
TABLES = {
    "self-play": (0.35, (LEARNER, LEARNER, LEARNER, LEARNER)),
    "two people against the AI": (0.30, (PERSON, LEARNER, PERSON, LEARNER)),
    "one person with the AI": (0.20, (PERSON, LEARNER, LEARNER, LEARNER)),
    "three people and the AI": (0.05, (PERSON, PERSON, PERSON, LEARNER)),
    "against the earlier AI": (0.10, (RIVAL, LEARNER, RIVAL, LEARNER)),
}
_RANK = jnp.asarray(RANK)
_CARD_RANK, _CARD = _RANK[jnp.asarray(ACTION_CARD)], jnp.asarray(ACTION_CARD)
_KIND, _ORO = jnp.asarray(ACTION_KIND), jnp.asarray(SUIT == DENARI)


class Others(NamedTuple):
    """The players that do not learn."""

    rival: dict  # parameters of the fixed network, also part of how people choose
    weights: jax.Array  # how people play: people.WEIGHTS
    spread: jax.Array  # how much people differ from each other, 0 for all alike


def others(rival, weights=people.WEIGHTS, spread=people.SPREAD):
    keep = {k: rival[k] for k in ("actor", "card", "takes", "kind")}  # no critic
    return Others(keep, jnp.asarray(weights, jnp.float32), jnp.asarray(spread, jnp.float32))


def person_features(obs, logp):
    """float32[moves, features] in the order of people.FEATURES; think.c has the same."""
    worth, captures, scopa, left = _outcomes(obs)
    ace = _KIND == ACE
    takes = jnp.where(ace[:, None], obs.table, obs.table & ~left)
    total = left @ _RANK
    held = jnp.zeros(11, jnp.int32).at[_RANK].add(obs.hand)
    columns = (
        jnp.maximum(logp, jnp.log(1e-4)),
        worth / 5 + 2 * scopa,
        scopa_risk(obs, left),
        captures & ~ace,
        takes.sum(1) / 3,
        scopa,
        ace,
        ace & ~obs.table.any(),
        (_KIND == LAY) & (held[_CARD_RANK] > 1),
        takes @ _ORO.astype(jnp.int32) + (captures & _ORO[_CARD]),
        takes[:, SETTEBELLO] | (captures & (_CARD == SETTEBELLO)),
        (total > 0) & (total <= 10),
        _CARD_RANK / 10,
    )
    return jnp.stack([c.astype(jnp.float32) for c in columns], 1)


def person_log_policy(rival, weights, obs, legal):
    score = person_features(obs, ppo.log_policy(rival, obs, legal)) @ weights
    return jax.nn.log_softmax(jnp.where(legal, score, -1e9))


def draw_people(key, who):
    """Four different people. Some choose more sharply than average, some less."""
    k1, k2 = jax.random.split(key)
    sharp = jnp.exp(jax.random.uniform(k1, (4, 1), minval=jnp.log(0.7), maxval=jnp.log(2.0)))
    sharp = jnp.where(who.spread.any(), sharp, 1.0)
    return sharp * (who.weights + who.spread * jax.random.normal(k2, (4, len(who.weights))))


def draw_table(key):
    """Kinds of the four seats for one training deal."""
    k1, k2 = jax.random.split(key)
    share = jnp.array([s for s, _ in TABLES.values()])
    kinds = jnp.array([k for _, k in TABLES.values()])[jax.random.choice(k1, len(TABLES), p=share)]
    return jnp.roll(kinds, jax.random.randint(k2, (), 0, 4))


def other_log_policy(who, kind, weights, obs, legal):
    """Of the rival or of a person, whichever `kind` says."""
    logp = ppo.log_policy(who.rival, obs, legal)
    score = person_features(obs, logp) @ weights
    person = jax.nn.log_softmax(jnp.where(legal, score, -1e9))
    return jnp.where(kind == PERSON, person, logp)


@partial(jax.jit, static_argnums=(3,))
def _play(params, who, kinds, deals, key):
    """Points of team 0 minus team 1, float32[deals]. Everybody is an average person."""

    def one(key):
        k_deal, k_play = jax.random.split(key)

        def turn(state, key):
            seat = engine.current_seat(state)
            obs, legal = engine.observe(state, seat), engine.legal_actions(state)
            mine = ppo.log_policy(params, obs, legal)
            logp = jnp.where(kinds[seat] == LEARNER, mine, other_log_policy(who, kinds[seat], who.weights, obs, legal))
            return engine.step(state, jax.random.categorical(key, logp)), None

        end, _ = jax.lax.scan(turn, engine.new_deal(k_deal), jax.random.split(k_play, 40))
        total = engine.points(end).total
        return (total[0] - total[1]).astype(jnp.float32)

    return jax.lax.map(one, jax.random.split(key, deals), batch_size=1024)


def measure(params, who, kinds, deals, seed=0):
    """Points per deal of seats 0 and 2 against 1 and 3, as (mean, standard error).
    Every deal is played twice with the teams swapped, always the same deals."""
    kinds, key = jnp.array(kinds), jax.random.PRNGKey(seed)
    x = (_play(params, who, kinds, deals, key) - _play(params, who, jnp.roll(kinds, 1), deals, key)) / 2
    return float(x.mean()), float(x.std() / deals**0.5)


EXAMS = {
    "rival": (LEARNER, RIVAL, LEARNER, RIVAL),  # against the earlier AI
    "people": (LEARNER, PERSON, LEARNER, PERSON),  # two AIs against two people
    "partner": (LEARNER, RIVAL, PERSON, RIVAL),  # with a person against two earlier AIs
}


def report(params, who, deals):
    """The three numbers that count, next to what the earlier AI gets on the same deals."""
    result = {}
    for name, kinds in EXAMS.items():
        mean, error = measure(params, who, kinds, deals)
        result[f"eval/{name}"], result[f"eval/{name}_se"] = mean, error
    return result
