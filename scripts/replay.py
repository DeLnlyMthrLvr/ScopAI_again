"""Play deals between any players and write a page to study them.

    python scripts/replay.py --out replay.html greedy,random careful,runs/main1

Each game is TEAM_A,TEAM_B or TEAM_A,TEAM_B,SEED. A team is a baseline (random,
greedy, careful), a checkpoint file, a folder of checkpoints or wandb:RUN_ID.
Team A sits in seats 0 and 2. The seed fixes the deal, the leader (seed % 4) and
every random choice.
"""
import argparse
from pathlib import Path

from scopai import replay
from scopai.models import load


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("games", nargs="+")
    parser.add_argument("--out", type=Path, default=Path("replay.html"))
    args = parser.parse_args()
    models, games = {}, []
    for i, spec in enumerate(args.games):
        a, b, *seed = spec.split(",")
        for name in (a, b):
            if name not in models:
                models[name] = load(name)
        games.append(replay.play(models[a], models[b], int(seed[0]) if seed else i + 1))
    args.out.write_text(replay.page(games), encoding="utf-8")
    print(f"{len(games)} games written to {args.out}")
