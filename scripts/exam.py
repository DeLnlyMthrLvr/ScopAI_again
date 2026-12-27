"""Give models an exam: how many points do they give away per decision?

    python scripts/exam.py runs/main1 runs/mixed careful        # mark these models
    python scripts/exam.py --think runs/mixed                   # the same when they think first
    python scripts/exam.py --build 300 --judge runs/main1       # make a new exam

A new exam takes half of its positions from runs/games and half from simulated tables.
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from scopai import exam, people
from scopai.models import load
from scopai.think import Thinker


def build(args):
    thinker = Thinker(load(args.judge).params, people.load(args.runs / "people.json"))
    rng, questions, began = np.random.default_rng(args.seed), [], time.time()
    real = list(exam.saved_games(args.runs / "games"))
    simulated = exam.simulated_games(thinker, rng)
    for i in itertools.count():
        if len(questions) >= args.build:
            break
        from_game = bool(real) and i % 2 == 0
        deal = real[rng.integers(len(real))] if from_game else next(simulated)
        q = exam.question(thinker, deal, int(rng.integers(2, 36)), int(rng.integers(2**31)), args.guesses, args.playouts)
        if len(q["options"]) > 1 and exam.useful(q) and q not in questions:
            questions.append(q | {"real": from_game})
            if len(questions) % 20 == 0:
                print(f"{len(questions)} questions, {time.time() - began:.0f} s", flush=True)
                args.file.write_text(json.dumps({"judge": str(load(args.judge).name), "questions": questions}))
    args.file.write_text(json.dumps({"judge": str(load(args.judge).name), "questions": questions}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", help="checkpoint, folder, wandb:RUN_ID, careful, greedy or random")
    parser.add_argument("--think", action="store_true", help="also let the networks think first (slow)")
    parser.add_argument("--file", type=Path, default=exam.FILE)
    parser.add_argument("--build", type=int, metavar="N", help="make a new exam with N questions")
    parser.add_argument("--judge", help="network that calculates the values, for --build")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--guesses", type=int, default=40000)
    parser.add_argument("--playouts", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.build:
        if not args.judge:
            parser.error("--build needs --judge")
        build(args)

    questions = exam.load(args.file)
    print(f"{len(questions.questions)} questions, {sum(q['real'] for q in questions.questions)} from saved games")
    print("points given away per decision (standard error), and against the first model")
    first = None
    for spec in args.models:
        model = load(spec)
        rows = [(model.name, exam.mark(model, questions))]
        if args.think and model.is_network:
            rows.append((f"{model.name}, thinking", exam.mark_thinking(Thinker(model.params, people.load(args.runs / "people.json")), questions)))
        for name, lost in rows:
            first = lost if first is None else first
            gap = lost - first
            n = len(lost) ** 0.5
            print(f"  {name:32s}{lost.mean():.3f} ({lost.std() / n:.3f})   {gap.mean():+.3f} ({gap.std() / n:.3f})")


if __name__ == "__main__":
    main()
