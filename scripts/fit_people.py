"""Learn how people play from the saved games, for the thinking AI.

    python scripts/fit_people.py --model ../0041001.pkl

Writes runs/people.json, which the next game uses. Use the model that plays the AI seats.
"""
import argparse
import math
from pathlib import Path

from scopai import people
from scopai.models import load
from scopai.think import Thinker


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="checkpoint file or folder of checkpoints")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()

    matches = people.decisions(Thinker(load(args.model).params), args.runs / "games")
    everything = [c for m in matches for c in m]
    if len(matches) < 5 or len(everything) < 200:
        raise SystemExit(f"Only {len(everything)} decisions in {len(matches)} matches. Play some more first.")
    # Each match is predicted by weights that never saw it.
    unseen = [(people.fit([c for j, m in enumerate(matches) if j != i for c in m]), match) for i, match in enumerate(matches)]
    score = sum(len(m) * math.log(people.fit_score(w, m)) for w, m in unseen) / len(everything)
    chance = sum(math.log(1 / len(x)) for x, _ in everything) / len(everything)
    weights = people.fit(everything)
    print(f"{len(everything)} decisions of people in {len(matches)} matches")
    print("Chance given to the moves people really made, in matches left out of the fit:")
    print(f"  random {math.exp(chance):.1%}   built-in weights {people.fit_score(people.WEIGHTS, everything):.1%} (may have seen them)   new fit {math.exp(score):.1%}")
    for name, w in zip(people.FEATURES, weights):
        print(f"  {name:26s}{w:+.2f}")
    people.save(args.runs / "people.json", weights, len(everything))
    print(f"Written to {args.runs / 'people.json'}. Restart the game to use it.")


if __name__ == "__main__":
    main()
