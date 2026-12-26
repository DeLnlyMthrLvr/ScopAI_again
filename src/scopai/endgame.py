"""Exact tools for the last tricks of a deal: the miniature game.

The remaining cards are dealt at random over the four hands and everything
already played is public. With 2 tricks left there are 2,520 deals, so the
whole tree fits in memory. The tree is built with the real engine, so a
learner that passes here has been tested on the real rules.

Values are points of team 0 minus points of team 1 at the end of the deal.
"""
from itertools import combinations
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import engine


def endgame_state(remaining, table=(), captured0=(), leader=0, scopas=(0, 0), last_capture=0):
    """Public situation with `remaining` still to be dealt (hands are blank)."""
    where = np.full(40, engine.CAPTURED + 1, np.int8)
    where[list(captured0)] = engine.CAPTURED
    where[list(table)] = engine.TABLE
    where[list(remaining)] = 0
    t = 40 - len(remaining)
    return engine.from_hands(where, leader)._replace(
        t=jnp.int32(t), scopas=jnp.array(scopas, jnp.int32), last_capture=jnp.int32(last_capture)
    )


def all_deals(remaining):
    """Every split of the remaining cards over four hands: int8[deals, 40], -1 elsewhere."""
    remaining = tuple(remaining)
    k = len(remaining) // 4
    out = []

    def rec(left, seat, owner):
        if seat == 4:
            row = np.full(40, -1, np.int8)
            for c, s in owner.items():
                row[c] = s
            out.append(row)
            return
        for hand in combinations(left, k):
            rec(tuple(c for c in left if c not in hand), seat + 1, owner | {c: seat for c in hand})

    rec(remaining, 0, {})
    return np.stack(out)


class Level(NamedTuple):
    """All decision nodes at one depth. Edges are the legal moves."""

    seat: int
    state: engine.State  # batched, one per node
    infoset: np.ndarray  # node -> what the player to move knows
    shared: np.ndarray  # node -> the same if partners could see each other's hand
    parent: np.ndarray  # edge -> node
    action: np.ndarray  # edge -> move id
    slot: np.ndarray  # edge -> (infoset, move) index
    slot_infoset: np.ndarray  # slot -> infoset
    shared_slot: np.ndarray
    shared_slot_infoset: np.ndarray


class Tree(NamedTuple):
    levels: list
    payoff: np.ndarray  # points at each final node
    deals: int


_legal = jax.jit(jax.vmap(engine.legal_actions))
_step = jax.jit(jax.vmap(engine.step))
_diff = jax.jit(jax.vmap(lambda s: (lambda p: p[0] - p[1])(engine.points(s).total)))


def _index(*columns):
    return np.unique(np.stack(columns, 1), axis=0, return_inverse=True)[1].reshape(-1)


def _slots(infoset, parent, action):
    pairs, slot = np.unique(np.stack([infoset[parent], action], 1), axis=0, return_inverse=True)
    return slot.reshape(-1), pairs[:, 0]


def build_tree(public: engine.State) -> Tree:
    remaining = np.flatnonzero((np.asarray(public.where) == 0))
    deals = all_deals(remaining)
    n = len(deals)
    where = np.where(deals >= 0, deals, np.asarray(public.where))
    state = jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + x.shape), public)._replace(where=jnp.asarray(where))
    bits = 1 << np.arange(40, dtype=np.int64)
    hands = np.stack([((deals == s) * bits).sum(1) for s in range(4)], 1)
    history = np.zeros(n, np.int64)
    levels = []
    for _ in range(len(remaining)):
        seat = int(engine.current_seat(jax.tree.map(lambda x: x[0], state)))
        infoset = _index(hands[:, seat], history)
        shared = _index(hands[:, seat], hands[:, (seat + 2) % 4], history)
        parent, action = np.nonzero(np.asarray(_legal(state)))
        slot, slot_infoset = _slots(infoset, parent, action)
        shared_slot, shared_slot_infoset = _slots(shared, parent, action)
        levels.append(
            Level(seat, state, infoset, shared, parent, action, slot, slot_infoset, shared_slot, shared_slot_infoset)
        )
        state = _step(jax.tree.map(lambda x: x[parent], state), jnp.asarray(action))
        hands, history = hands[parent], _index(history[parent], action)
    return Tree(levels, np.asarray(_diff(state), float), n)


def normalise(weights, level):
    """Turn non-negative slot weights into move probabilities per infoset."""
    total = np.bincount(level.slot_infoset, weights)[level.slot_infoset]
    count = np.bincount(level.slot_infoset)[level.slot_infoset]
    return np.where(total > 0, weights / np.where(total > 0, total, 1), 1 / count)


def uniform_policy(tree):
    return [normalise(np.zeros(len(v.slot_infoset)), v) for v in tree.levels]


def value(tree, policy):
    v = tree.payoff
    for level, p in zip(reversed(tree.levels), reversed(policy)):
        v = np.bincount(level.parent, p[level.slot] * v, len(level.infoset))
    return v.mean()


def best_response(tree, policy, seats, share_cards=False):
    """Best value the given seats can reach while the others keep `policy`.

    With one seat this is exact. With two partners and share_cards=True they
    see each other's hand, which is an upper bound on what they could do.
    The value is from the point of view of the responding team.
    """
    assert len(seats) == 1 or share_cards
    sign = 1 if seats[0] % 2 == 0 else -1
    reach = [np.full(tree.deals, 1 / tree.deals)]  # chance and the other seats only
    for level, p in zip(tree.levels, policy):
        r = reach[-1][level.parent]
        reach.append(r if level.seat in seats else r * p[level.slot])
    v = sign * tree.payoff
    for level, p, r in zip(reversed(tree.levels), reversed(policy), reversed(reach[1:])):
        n = len(level.infoset)
        if level.seat not in seats:
            v = np.bincount(level.parent, p[level.slot] * v, n)
            continue
        slot = level.shared_slot if share_cards else level.slot
        owner = level.shared_slot_infoset if share_cards else level.slot_infoset
        score = np.bincount(slot, r * v)
        best = np.full(owner.max() + 1, -np.inf)
        np.maximum.at(best, owner, score)
        first = np.full(owner.max() + 1, len(owner))
        hit = np.flatnonzero(score == best[owner])
        np.minimum.at(first, owner[hit], hit)
        chosen = first[owner[slot]] == slot
        v = np.bincount(level.parent, chosen * v, n)
    return v.mean()


def solve(tree, iterations=1000):
    """CFR+ with four separate players. Returns the average policy."""
    regret = [np.zeros(len(v.slot_infoset)) for v in tree.levels]
    average = [np.zeros(len(v.slot_infoset)) for v in tree.levels]
    for it in range(1, iterations + 1):
        policy = [normalise(r, v) for r, v in zip(regret, tree.levels)]
        # reach of each seat (columns 0-3) and of chance is uniform
        reach = [np.ones((tree.deals, 4))]
        for level, p in zip(tree.levels, policy):
            r = reach[-1][level.parent].copy()
            r[:, level.seat] *= p[level.slot]
            reach.append(r)
        v = tree.payoff
        for d in reversed(range(len(tree.levels))):
            level, p, r = tree.levels[d], policy[d], reach[d]
            s = level.seat
            node = np.bincount(level.parent, p[level.slot] * v, len(level.infoset))
            others = np.delete(r, s, 1).prod(1)[level.parent]
            gain = (v - node[level.parent]) * others * (1 if s % 2 == 0 else -1)
            regret[d] = np.maximum(regret[d] + np.bincount(level.slot, gain), 0)
            own = np.zeros(level.infoset.max() + 1)
            own[level.infoset] = r[:, s]
            average[d] += it * own[level.slot_infoset] * p
            v = node
    return [normalise(a, v) for a, v in zip(average, tree.levels)]


class Report(NamedTuple):
    value: float  # team 0 minus team 1
    single_gain: float  # most any one player gains by deviating
    team_gain_bound: float  # most a team could gain, even if partners saw both hands


def report(tree, policy):
    base = value(tree, policy)
    own = [base, -base]
    single = max(best_response(tree, policy, (s,)) - own[s % 2] for s in range(4))
    team = max(best_response(tree, policy, (s, s + 2), share_cards=True) - own[s] for s in (0, 1))
    return Report(float(base), float(single), float(team))


def random_deal(public, deals):
    """start(key) for ppo.train: the same situation with a random split of the cards."""
    where = jnp.asarray(np.where(deals >= 0, deals, np.asarray(public.where)))

    def start(key):
        return public._replace(where=where[jax.random.randint(key, (), 0, len(deals))])

    return start


def policy_of(tree, probabilities, chunk=4096):
    """Exact move probabilities of a player at every infoset.

    probabilities(observation, legal) returns one probability per move.
    """

    @jax.jit
    def batch(states):
        def one(s):
            return probabilities(engine.observe(s, engine.current_seat(s)), engine.legal_actions(s))

        return jax.vmap(one)(states)

    out = []
    for level in tree.levels:
        node = np.unique(level.infoset, return_index=True)[1]  # one node per infoset
        states = jax.tree.map(lambda x: np.asarray(x)[node], level.state)
        order = np.argsort(level.slot, kind="stable")
        first = order[np.unique(level.slot[order], return_index=True)[1]]
        move = level.action[first]
        p = np.zeros(len(level.slot_infoset))
        for a in range(0, len(node), chunk):
            probs = np.asarray(batch(jax.tree.map(lambda x: x[a : a + chunk], states)))
            mine = (level.slot_infoset >= a) & (level.slot_infoset < a + chunk)
            p[mine] = probs[level.slot_infoset[mine] - a, move[mine]]
        out.append(normalise(p, level))
    return out
