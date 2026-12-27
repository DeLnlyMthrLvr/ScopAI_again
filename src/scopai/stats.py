"""What happens in the games: scopas, aces, openings, risky tables, match length.

`deal_stats` reads everything from a finished deal, because its state keeps the
whole history. The numbers are for people; training never sees them.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import engine
from .cards import DENARI, RANK, SETTEBELLO, SUIT
from .evaluate import play_deal
from .models import as_players, team_params

_RANK = jnp.asarray(RANK)
_ORO = jnp.asarray(SUIT == DENARI)


def deal_stats(state):
    """Counts for one finished deal, float32[2] each: one entry per team."""
    steps = jnp.arange(40)
    seat = (state.leader + steps) % 4
    by_team = jax.nn.one_hot(seat % 2, 2)
    card, rank = state.played, _RANK[state.played]
    ace = rank == 1
    n_taken = state.taken.sum(1)
    captures = ace | (n_taken > 0)

    # Table after each move: cards laid so far that nobody has taken yet.
    laid = jnp.where((~captures)[:, None], jax.nn.one_hot(card, 40, dtype=jnp.int32), 0)
    table = (jnp.cumsum(laid, 0) - jnp.cumsum(state.taken.astype(jnp.int32), 0)) > 0
    total = table @ _RANK
    empty = ~table.any(1)
    scopa = captures & ~ace & empty & (steps < 39)
    # The next player could take everything with one card. Its last play never scores.
    open_table = (total >= 2) & (total <= 10) & (steps < 38)
    punished = open_table & jnp.append(scopa[1:], False)

    # First card of the deal: did its player hold another of the same rank?
    same_rank = (rank == rank[0]) & (seat == seat[0])
    opened_with_copy = same_rank.sum() > 1

    def per_team(flag):
        return flag.astype(jnp.float32) @ by_team

    points = engine.points(state)
    oro_taken = (state.taken & _ORO).any(1) | (captures & _ORO[card])
    settebello = (state.taken[:, SETTEBELLO] | (card == SETTEBELLO)) & captures
    return {
        "scopas": per_team(scopa),
        "captures": per_team(captures),
        "cards_taken": per_team(jnp.where(captures, n_taken + 1, 0)),
        "sum_captures": per_team(~ace & (n_taken > 1)),
        "oro_captures": per_team(oro_taken),
        "aces": per_team(ace),
        "aces_on_empty": per_team(ace & (n_taken == 0)),
        "ace_cards": per_team(jnp.where(ace, n_taken, 0)),
        "ace_rounds": per_team(jnp.where(ace, steps // 4 + 1, 0)),
        "open_tables": per_team(open_table),
        "open_punished": per_team(punished),
        "opened": per_team(steps == 0),
        "opened_with_copy": per_team((steps == 0) & ~ace & opened_with_copy),
        "opened_with_ace": per_team((steps == 0) & ace),
        "settebello_captured": per_team(settebello),
        "settebello_round": per_team(jnp.where(settebello, steps // 4 + 1, 0)),
        **{f"points_{k}": v.astype(jnp.float32) for k, v in points._asdict().items()},
        "points": points.total.astype(jnp.float32),
    }


@partial(jax.jit, static_argnums=(2, 3))
def _play_both_ways(key, params, acts, deals):
    a, b = as_players(acts, params)

    def pair(key):
        k_deal, k1, k2 = jax.random.split(key, 3)
        start = engine.new_deal(k_deal)
        first, _ = play_deal(k1, start, (a, b, a, b))
        second, _ = play_deal(k2, start, (b, a, b, a))
        x, y = deal_stats(first), deal_stats(second)
        return {k: jnp.stack([x[k], y[k][::-1]]) for k in x}

    return jax.lax.map(pair, jax.random.split(key, deals), batch_size=512)


def play_both_ways(key, a, b, deals):
    """Statistics of `deals` deals between two models, each played twice with the
    teams swapped: the same games as evaluate.compare.

    Every array is [deals, 2, 2]: the second axis is who led (0 = a, 1 = b), the
    last is whose number it is.
    """
    return jax.device_get(_play_both_ways(key, team_params(a, b), (a.act, b.act), deals))


def chain_matches(points, target=21, margin=2):
    """Split deals into matches: the lead alternates and each deal is used once.

    Players do not know the match score, so deals are independent and can be
    put in any order. `points` comes from `in_match_order`. Returns (winner,
    position of the first deal, number of deals) for every complete match.
    """
    score, start, matches = np.zeros(2), 0, []
    for i, deal in enumerate(points):
        score += deal
        if score.max() >= target and abs(score[0] - score[1]) >= margin:
            matches.append((int(score.argmax()), start, i + 1 - start))
            score, start = np.zeros(2), i + 1
    return matches


def in_match_order(x):
    """[deals, 2, 2] -> [2 * deals, 2], team A and team B leading in turn.

    The two games with the same cards are kept half the list apart, so that
    they do not land in the same match.
    """
    x = np.asarray(x)
    return np.stack([x[:, 0], np.roll(x[:, 1], len(x) // 2, axis=0)], 1).reshape(-1, 2)


def edge(games):
    """Points per deal of team A minus team B, as (mean, standard error)."""
    diff = np.asarray(games["points"])
    diff = (diff[..., 0] - diff[..., 1]).mean(1)
    return float(diff.mean()), float(diff.std() / len(diff) ** 0.5)


def _ratio(a, b):
    return float(a / b) if b else float("nan")


def _style(s):
    """How a side plays. `s` maps each count to its total over all deals."""
    return {
        "sum_capture_share": _ratio(s["sum_captures"], s["captures"]),
        "cards_per_capture": _ratio(s["cards_taken"], s["captures"]),
        "ace_cards_taken": _ratio(s["ace_cards"], s["aces"]),
        "ace_wasted_share": _ratio(s["aces_on_empty"], s["aces"]),
        "ace_round": _ratio(s["ace_rounds"], s["aces"]),
        "open_tables_per_deal": float(s["open_tables"]),
        "open_table_punished_share": _ratio(s["open_punished"], s["open_tables"]),
        "opening_from_pair_share": _ratio(s["opened_with_copy"], s["opened"] - s["opened_with_ace"]),
        "opening_ace_share": _ratio(s["opened_with_ace"], s["opened"]),
        "settebello_round": _ratio(s["settebello_round"], s["settebello_captured"]),
    }


def self_play_report(games):
    """Numbers for a player against itself, both teams together."""
    per_deal = {k: float(np.asarray(v).sum(-1).mean()) for k, v in games.items()}
    points = in_match_order(games["points"])
    matches = chain_matches(points)
    scopas = in_match_order(games["scopas"]).sum(1)
    diff = np.asarray(games["points"])
    diff = diff[..., 0] - diff[..., 1]
    report = {
        "scopas_per_deal": per_deal["scopas"],
        "points_per_deal": per_deal["points"],
        "captures_per_deal": per_deal["captures"],
        "leader_edge": float((diff[:, 0] - diff[:, 1]).mean() / 2),
        **_style(per_deal),
    }
    if matches:
        report["deals_per_match"] = float(np.mean([n for _, _, n in matches]))
        report["scopas_per_match"] = float(np.mean([scopas[i : i + n].sum() for _, i, n in matches]))
    return report


def rival_report(games):
    """Numbers for team A against another team."""
    mean = {k: np.asarray(v).mean((0, 1)) for k, v in games.items()}
    matches = chain_matches(in_match_order(games["points"]))
    report = {
        "scopas_made": float(mean["scopas"][0]),
        "scopas_conceded": float(mean["scopas"][1]),
        **{
            "edge_" + k.removeprefix("points_"): float(v[0] - v[1])
            for k, v in mean.items()
            if k.startswith("points_")
        },
        **{k: v for k, v in _style({k: v[0] for k, v in mean.items()}).items() if k.startswith(("open_", "ace_"))},
    }
    if matches:
        report["match_win_rate"] = float(np.mean([w == 0 for w, _, _ in matches]))
        report["matches"] = len(matches)
    return report


def full_report(model, rivals, deals, key=None):
    """All numbers for one model, named as they appear in W&B.

    eval/ holds the points per deal against each rival, vs_NAME/ how those games
    went, games/ the model against itself.
    """
    key = jax.random.PRNGKey(1) if key is None else key
    report = {}
    for rival in rivals:
        games = play_both_ways(key, model, rival, deals)
        report[f"eval/{rival.name}"], report[f"eval/{rival.name}_se"] = edge(games)
        report |= {f"vs_{rival.name}/{k}": v for k, v in rival_report(games).items()}
    return report | {f"games/{k}": v for k, v in self_play_report(play_both_ways(key, model, model, deals)).items()}
