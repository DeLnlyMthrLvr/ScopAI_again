import random

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from reference import Deal, to_card
from scopai import engine
from scopai.actions import ACE, ACTION_CARD, ACTION_KIND, ACTION_SET, SET_MASK
from scopai.cards import NUM_CARDS, card

step = jax.jit(engine.step)
legal_fn = jax.jit(engine.legal_actions)
points = jax.jit(engine.points)
observe = jax.jit(engine.observe)
D, C, P, F = "denari", "cuori", "picche", "fiori"


def position(hand, table, t=0, last_capture=-1, scopas=(0, 0)):
    """Seat 0 to move. Cards not mentioned are parked in seat 1's hand."""
    where = np.full(40, 1)
    where[[card(*c) for c in hand]] = 0
    where[[card(*c) for c in table]] = engine.TABLE
    s = engine.from_hands(where, leader=(-t) % 4)
    return s._replace(t=jnp.int32(t), last_capture=jnp.int32(last_capture), scopas=jnp.array(scopas))


def captures(state, played):
    """The set of legal capture sets for one card, as sets of card ids."""
    legal = np.asarray(legal_fn(state))
    table = frozenset(np.flatnonzero(np.asarray(state.where) == engine.TABLE).tolist())
    out = set()
    for a in np.flatnonzero(legal & (ACTION_CARD == card(*played))):
        ace = ACTION_KIND[a] == ACE
        out.add(table if ace else frozenset(np.flatnonzero(SET_MASK[ACTION_SET[a]]).tolist()))
    return out


def ids(*cards):
    return frozenset(card(*c) for c in cards)


def play(state, played, taken=()):
    legal = np.asarray(legal_fn(state))
    for a in np.flatnonzero(legal & (ACTION_CARD == card(*played))):
        if ACTION_KIND[a] == ACE or frozenset(np.flatnonzero(SET_MASK[ACTION_SET[a]])) == ids(*taken):
            return step(state, int(a))
    raise AssertionError(f"{played} taking {taken} is not legal")


# --- captures -------------------------------------------------------------


def test_sum_capture():
    s = position([(7, C)], [(3, C), (4, F)])
    assert captures(s, (7, C)) == {ids((3, C), (4, F))}


def test_player_chooses_between_sums():
    s = position([(7, C)], [(3, C), (4, F), (5, D), (2, D)])
    assert captures(s, (7, C)) == {ids((3, C), (4, F)), ids((5, D), (2, D))}


def test_single_card_comes_before_sum():
    s = position([(7, C)], [(7, P), (3, C), (4, F)])
    assert captures(s, (7, C)) == {ids((7, P))}


def test_player_chooses_which_seven():
    s = position([(7, C)], [(7, P), (7, D)])
    assert captures(s, (7, C)) == {ids((7, P)), ids((7, D))}


def test_capture_is_mandatory_and_laying_needs_no_capture():
    s = position([(7, C), (9, C)], [(7, P)])
    assert captures(s, (7, C)) == {ids((7, P))}
    assert captures(s, (9, C)) == {frozenset()}


# --- aces and scopa -------------------------------------------------------


def test_ace_takes_everything_without_scopa():
    s = play(position([(1, C)], [(10, P), (4, F), (2, D)]), (1, C))
    assert set(np.flatnonzero(s.where == engine.CAPTURED)) == ids((1, C), (10, P), (4, F), (2, D))
    assert s.scopas.tolist() == [0, 0] and s.last_capture == 0


def test_ace_on_empty_table_goes_to_own_pile():
    s = play(position([(1, C)], []), (1, C))
    assert s.where[card(1, C)] == engine.CAPTURED and s.last_capture == 0
    assert not (s.where == engine.TABLE).any()


def test_scopa():
    s = play(position([(7, C)], [(3, C), (4, F)]), (7, C), [(3, C), (4, F)])
    assert s.scopas.tolist() == [1, 0]


def test_no_scopa_when_cards_remain():
    s = play(position([(7, C)], [(3, C), (4, F), (9, F)]), (7, C), [(3, C), (4, F)])
    assert s.scopas.tolist() == [0, 0]


@pytest.mark.parametrize("t,expected", [(38, 1), (39, 0)])
def test_last_play_is_never_scopa(t, expected):
    s = play(position([(7, C)], [(7, P)], t=t), (7, C), [(7, P)])
    assert s.scopas.tolist() == [expected, 0]


def test_leftovers_go_to_last_capturing_team():
    s = play(position([(9, C)], [(7, P), (4, F)], t=39, last_capture=1), (9, C))
    assert set(np.flatnonzero(s.where == engine.CAPTURED + 1)) == ids((9, C), (7, P), (4, F))


# --- scoring --------------------------------------------------------------


def score(team0):
    where = np.full(40, engine.CAPTURED + 1)
    where[[card(*c) for c in team0]] = engine.CAPTURED
    return points(engine.from_hands(where))


def test_napola():
    for n, expected in [(2, 0), (3, 3), (5, 5), (10, 10)]:
        assert score([(r, D) for r in range(1, n + 1)]).napola.tolist() == [expected, 0]
    assert score([(r, D) for r in (1, 2, 4, 5)]).napola[0] == 0


def test_settebello_does_not_depend_on_scopas():
    s = engine.from_hands(np.full(40, engine.CAPTURED + 1))._replace(scopas=jnp.array([3, 0]))
    assert points(s).settebello.tolist() == [0, 1]


def test_primiera_four_sevens_beat_everything():
    assert score([(7, x) for x in (C, P, F, D)]).primiera.tolist() == [1, 0]


def test_primiera_needs_all_suits():
    assert score([(7, x) for x in (C, P, F)]).primiera.tolist() == [0, 1]


def test_primiera_tie_gives_no_point():
    """Two sevens and two sixes each: 78 against 78."""
    team0 = [(7, C), (7, P), (6, F), (6, D)]
    team1 = [(6, C), (6, P), (7, F), (7, D)]
    where = np.full(40, engine.TABLE)  # other cards left out of the comparison
    where[[card(*c) for c in team0]] = engine.CAPTURED
    where[[card(*c) for c in team1]] = engine.CAPTURED + 1
    assert points(engine.from_hands(where)).primiera.tolist() == [0, 0]
    where[[card(6, D), card(5, D)]] = engine.TABLE, engine.CAPTURED  # 75 against 78
    assert points(engine.from_hands(where)).primiera.tolist() == [0, 1]


def test_primiera_both_teams_missing_a_suit():
    """Team 0 has no cuori, team 1 has no picche: nobody scores."""
    team0 = [(r, P) for r in range(1, 11)] + [(7, F), (7, D)]
    assert score(team0).primiera.tolist() == [0, 0]


def test_ties_give_no_point():
    p = score([(r, s) for r in range(1, 6) for s in (C, P, F, D)])
    assert p.cards.tolist() == [0, 0] and p.denari.tolist() == [0, 0]


@pytest.mark.parametrize(
    "a,b,winner", [(20, 5, -1), (21, 19, 0), (21, 20, -1), (22, 21, -1), (23, 21, 0), (21, 21, -1), (3, 25, 1)]
)
def test_match_end(a, b, winner):
    assert engine.match_winner(jnp.array([a, b])) == winner


# --- dealing --------------------------------------------------------------


def test_invalid_deals_are_detected():
    ok = np.asarray(engine.new_deal(jax.random.PRNGKey(0)).where)
    assert engine.valid_deal(jnp.asarray(ok))

    def swap_until(seat, wanted):
        """Give `wanted` to seat in exchange for its other cards."""
        w = ok.copy()
        for c in wanted:
            if w[c] != seat:
                give = next(x for x in np.flatnonzero(w == seat) if x not in wanted)
                w[c], w[give] = seat, w[c]
        return engine.valid_deal(jnp.asarray(w))

    assert not swap_until(0, [card(4, s) for s in (C, P, F, D)])  # four of a rank
    assert not swap_until(1, [card(r, s) for s in (C, D) for r in range(1, 6)])  # no figure
    assert not swap_until(2, [card(r, C) for r in range(1, 11)])  # no denari


def test_every_deal_is_valid():
    where = np.asarray(jax.vmap(lambda k: engine.new_deal(k).where)(jax.random.split(jax.random.PRNGKey(5), 2000)))
    for w in where:
        for seat in range(4):
            hand = np.flatnonzero(w == seat)
            ranks = [i % 10 + 1 for i in hand]
            assert len(hand) == 10 and max(ranks) >= 8 and hand.max() >= 30
            assert all(ranks.count(r) < 4 for r in ranks)


# --- whole deals ----------------------------------------------------------


@pytest.mark.parametrize("seed", range(300))
def test_matches_reference_engine(seed):
    rng = random.Random(seed)
    leader = seed % 4
    s = engine.new_deal(jax.random.PRNGKey(seed), leader)
    where = np.asarray(s.where)
    ref = Deal([{to_card(i) for i in np.flatnonzero(where == p)} for p in range(4)], leader)
    assert all(len(h) == 10 for h in ref.hands)
    for _ in range(40):
        table = np.asarray(s.where) == engine.TABLE
        moves = {}
        for a in np.flatnonzero(np.asarray(legal_fn(s))):
            taken = table if ACTION_KIND[a] == ACE else SET_MASK[ACTION_SET[a]]
            moves[(to_card(ACTION_CARD[a]), frozenset(to_card(i) for i in np.flatnonzero(taken)))] = int(a)
        assert set(moves) == ref.legal()
        assert int(engine.current_seat(s)) == ref.seat
        move = rng.choice(sorted(moves, key=lambda m: moves[m]))
        ref.play(*move)
        s = step(s, moves[move])
        now = np.asarray(s.where)
        assert {to_card(i) for i in np.flatnonzero(now == engine.TABLE)} == ref.table
        assert not any(r == 1 for r, _ in ref.table)
        assert s.scopas.tolist() == ref.scopas
    for team in (0, 1):
        assert {to_card(i) for i in np.flatnonzero(now == engine.CAPTURED + team)} == ref.piles[team]
    assert np.asarray(points(s).total).tolist() == ref.score()


# --- hidden information ---------------------------------------------------


def test_observation_does_not_leak_hidden_hands():
    """Reshuffling the other three hands must not change what a seat sees."""
    rng = np.random.default_rng(0)
    for seed in range(20):
        s = engine.new_deal(jax.random.PRNGKey(seed))
        for _ in range(seed):
            s = step(s, int(rng.choice(np.flatnonzero(np.asarray(legal_fn(s))))))
        for seat in range(4):
            where = np.asarray(s.where).copy()
            hidden = np.flatnonzero((where < 4) & (where != seat))
            where[hidden] = rng.permutation(where[hidden])
            other = s._replace(where=jnp.asarray(where))
            jax.tree.map(np.testing.assert_array_equal, observe(s, seat), observe(other, seat))


def test_observation_is_relative_to_viewer():
    s = position([(7, C)], [(3, C), (4, F)])
    s = play(s, (7, C), [(3, C), (4, F)])
    mine, theirs = observe(s, 2), observe(s, 1)
    assert mine.scopas.tolist() == [1, 0] and theirs.scopas.tolist() == [0, 1]
    assert mine.captured[0].sum() == 3 and theirs.captured[1].sum() == 3
    assert mine.played_by[0] == 2 and theirs.played_by[0] == 3
    assert mine.last_capture == 0 and theirs.last_capture == 1
