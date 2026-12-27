"""The statistics are recounted with the independent reference engine."""
import jax
import numpy as np
import pytest

from reference import Deal, to_card
from scopai import engine, replay, stats
from scopai.evaluate import compare, play_deal
from scopai.models import BASELINES, as_players, from_params, team_params
from scopai.players import careful_player, greedy_player, random_player
from scopai.ppo import init_params

deal_stats = jax.jit(stats.deal_stats)


@pytest.mark.parametrize("seed", range(12))
def test_deal_stats_match_a_recount(seed):
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    start = engine.new_deal(k1, seed % 4)
    mix = [random_player, greedy_player, careful_player]
    state, actions = play_deal(k2, start, [mix[(seed + i) % 3] for i in range(4)])
    where = np.asarray(start.where)
    ref = Deal([{to_card(i) for i in np.flatnonzero(where == p)} for p in range(4)], seed % 4)

    names = "scopas captures cards_taken sum_captures aces aces_on_empty ace_cards ace_rounds open_tables"
    names += " open_punished opened_with_copy opened_with_ace settebello_captured settebello_round oro_captures"
    count = {n: [0, 0] for n in names.split()}
    was_open = None  # team that just left a table one card can clear
    for t, a in enumerate(np.asarray(actions)):
        team, hand, table = ref.seat % 2, set(ref.hands[ref.seat]), set(ref.table)
        card, taken = replay.describe(a, replay.ids([to_card(i) in table for i in range(40)]))
        card, taken = to_card(card), frozenset(map(to_card, taken))
        before = list(ref.scopas)
        ref.play(card, taken)
        scopa = ref.scopas != before

        def add(name, amount=1):
            count[name][team] += amount

        if scopa:
            add("scopas")
            if was_open is not None:
                count["open_punished"][was_open] += 1
        if card[0] == 1:
            add("aces"), add("ace_cards", len(taken)), add("ace_rounds", t // 4 + 1)
            add("aces_on_empty", int(not table))
        if taken or card[0] == 1:
            add("captures"), add("cards_taken", len(taken) + 1)
            add("sum_captures", int(card[0] != 1 and len(taken) > 1))
            add("oro_captures", int(any(s == "d" for _, s in taken | {card})))
            if (7, "d") in taken | {card}:
                add("settebello_captured"), add("settebello_round", t // 4 + 1)
        if t == 0:
            add("opened_with_ace", int(card[0] == 1))
            add("opened_with_copy", int(card[0] != 1 and sum(r == card[0] for r, _ in hand) > 1))
        total = sum(r for r, _ in ref.table)
        was_open = team if ref.table and total <= 10 and t < 38 else None
        if was_open is not None:
            add("open_tables")

    got = deal_stats(state)
    for name, expected in count.items():
        assert got[name].tolist() == expected, name
    assert got["points"].tolist() == ref.score()


def test_same_games_as_compare():
    key = jax.random.PRNGKey(3)
    mean, se = compare(key, (careful_player,) * 2, (greedy_player,) * 2, 64)
    games = stats.play_both_ways(key, BASELINES["careful"], BASELINES["greedy"], 64)
    np.testing.assert_allclose(stats.edge(games), (mean, se), rtol=1e-5)


def test_chain_matches():
    # 20-19 is over 21 only after the third deal, and 22-21 needs another one
    points = [[10, 9], [10, 10], [2, 2], [3, 0], [21, 0], [5, 5]]
    assert stats.chain_matches(points) == [(0, 0, 4), (0, 4, 1)]


def test_match_order_alternates_the_lead_and_separates_equal_cards():
    deals = np.arange(8)
    x = np.stack([np.stack([deals, deals]), np.stack([deals, deals]) + 100]).transpose(2, 0, 1)
    order = stats.in_match_order(x)[:, 0]
    assert (order[::2] < 100).all() and (order[1::2] >= 100).all()
    assert sorted(order.tolist()) == sorted(x[..., 0].ravel().tolist())
    where = {v: i for i, v in enumerate(order.tolist())}
    assert min(abs(where[d] - where[d + 100]) for d in range(8)) >= 7


def test_self_play_is_symmetric_and_networks_share_code():
    a = from_params(init_params(jax.random.PRNGKey(0), 16), "a")
    b = from_params(init_params(jax.random.PRNGKey(1), 16), "b")
    p, q = as_players((a.act, a.act), team_params(a, a))
    assert p is q
    p, q = as_players((a.act, b.act), team_params(a, b))
    assert p is not q
    key = jax.random.PRNGKey(0)
    ab = stats.edge(stats.play_both_ways(key, a, b, 32))
    ba = stats.edge(stats.play_both_ways(key, b, a, 32))
    np.testing.assert_allclose(ab[0], -ba[0], atol=1.5)  # other random moves, so not exact
    report = stats.full_report(a, [BASELINES["greedy"]], 32)
    assert report["eval/greedy"] < 0 and 0 <= report["games/sum_capture_share"] <= 1
