"""How people play, learned from saved games.

A person picks each legal move with a chance that grows with a weighted sum of a few
plain features and of how much the network likes the move. think.py uses this to guess
what people hold from what they play, and to foresee what they will play.

`scripts/fit_people.py` fits the weights again when there are more games.
"""
import json
from pathlib import Path

import numpy as np

# In the order of think.c. "worth" and "risk" are those of the careful player.
FEATURES = (
    "network likes it",
    "worth of the cards won",
    "risk of giving a scopa",
    "captures without an ace",
    "number of cards taken",
    "makes scopa",
    "plays an ace",
    "ace on an empty table",
    "lays a card held twice",
    "wins denari",
    "wins the settebello",
    "leaves 10 or less",
    "high card",
)
# 738 decisions in 33 saved matches, 28 December 2026. In half of them the AI's
# suggestions may have been on screen.
WEIGHTS = (0.116, 0.642, -2.052, 1.891, 1.068, 0.231, -0.229, -0.866, 0.191, 0.210, 0.230, -0.506, 1.934)
# How uncertain each weight is, used as a measure of how much people may differ.
SPREAD = (0.01, 0.30, 0.37, 0.25, 0.48, 0.76, 0.36, 0.43, 0.13, 0.24, 0.72, 0.26, 0.22)


def load(path):
    """Weights fitted on this computer, or the built-in ones."""
    path = Path(path)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get("features") == list(FEATURES):
            return saved["weights"]
    return WEIGHTS


def save(path, weights, decisions):
    data = {"features": list(FEATURES), "weights": [round(float(w), 4) for w in weights], "decisions": decisions}
    Path(path).write_text(json.dumps(data, indent=1))


def decisions(thinker, folder):
    """Every choice that a person made in the saved games, as a list with, per match,
    a list of (features of the legal moves, index of the move played). Moves made with
    the AI's suggestions on screen are left out; older games do not say."""
    matches = []
    for file in sorted(Path(folder).glob("*.json")):
        saved, found = json.loads(file.read_text()), []
        person = [s["model"] is None for s in saved["seats"]]
        for deal in saved["deals"]:
            hands, actions = np.array(deal["hands"], np.int8), deal["actions"]
            for t, action in enumerate(actions):
                if person[(deal["leader"] + t) % 4] and t + 1 not in deal.get("advised", ()):
                    options, _, features = thinker.look(hands, deal["leader"], actions[:t])
                    if len(options) > 1:
                        found.append((features, options.index(action)))
        if found:
            matches.append(found)
    return matches


def chances(weights, features):
    score = features @ np.asarray(weights, float)
    score = np.exp(score - score.max())
    return score / score.sum()


def fit(choices, strength=1.0, rounds=30):
    """Most likely weights for a list of choices, drawn towards zero by `strength`."""
    w = np.zeros(len(FEATURES))
    for _ in range(rounds):  # Newton's method; the problem has a single optimum
        slope, curve = -strength * w, strength * np.eye(len(w))
        for x, k in choices:
            p = chances(w, x)
            mean = p @ x
            slope = slope + x[k] - mean
            curve = curve + (x * p[:, None]).T @ x - np.outer(mean, mean)
        change = np.linalg.solve(curve, slope)
        w = w + change
        if np.abs(change).max() < 1e-6:
            break
    return w


def fit_score(weights, choices):
    """Typical (geometric mean) chance given to the moves that people really made."""
    return float(np.exp(np.mean([np.log(chances(weights, x)[k]) for x, k in choices])))
