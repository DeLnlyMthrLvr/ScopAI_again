"""Test trained models: who beats whom, and how they play.

    python scripts/analyse.py runs/main1 careful                       # these models against each other
    python scripts/analyse.py --history wandb:RUN_ID                   # did one run keep improving?
    python scripts/analyse.py --history wandb:RUN_ID --wandb           # and draw it in W&B

With --history, up to --count checkpoints of a run are compared with the last
one and with the simple players. With --wandb the numbers and sample games go to
a separate run called "NAME games", so the training run is not touched. Use it
for runs that were trained before these statistics existed.
"""
import argparse

import jax

from scopai import replay
from scopai.models import history, load
from scopai.stats import edge, full_report, play_both_ways

SIMPLE = [load("greedy"), load("careful")]


def head_to_head(models, deals):
    """Points per deal of every model (row) against every other (column)."""
    print("Points per deal, row minus column (standard error)\n")
    names = [m.name for m in models]
    wide = max(map(len, names)) + 2
    print(" " * wide + "".join(f"{n:>{max(len(n), 13) + 2}}" for n in names))
    results = {}
    for i, a in enumerate(models):
        line = f"{a.name:<{wide}}"
        for j, b in enumerate(models):
            if i < j:
                results[i, j] = edge(play_both_ways(jax.random.PRNGKey(1), a, b, deals))
            mean, se = results.get((i, j)) or [f * x for f, x in zip((-1, 1), results.get((j, i), (0, 0)))]
            text = "-" if i == j else f"{mean:+.2f} ({se:.2f})"
            line += f"{text:>{max(len(b.name), 13) + 2}}"
        print(line, flush=True)


def show(report):
    for name, value in report.items():
        print(f"  {name:<40}{value:9.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", help="baselines, checkpoint files, folders or wandb:RUN_ID")
    parser.add_argument("--history", metavar="RUN", help="a folder of checkpoints or wandb:RUN_ID")
    parser.add_argument("--count", type=int, default=10, help="checkpoints to take from --history")
    parser.add_argument("--deals", type=int, default=1024, help="each is played twice, with the teams swapped")
    parser.add_argument("--best-move", action="store_true", help="models always play their likeliest move")
    parser.add_argument("--wandb", action="store_true", help="log --history to W&B")
    parser.add_argument("--project", default="scopai")
    args = parser.parse_args()
    if bool(args.models) == bool(args.history):
        parser.error("give either models or --history")
    if args.wandb and not args.history:
        parser.error("--wandb needs --history")

    if args.models:
        models = [load(m, args.best_move) for m in args.models]
        if len(models) > 1:
            head_to_head(models, args.deals)
        for model in models:
            print(f"\n{model.name}")
            show(full_report(model, SIMPLE, args.deals))
        return

    name, files = history(args.history, args.count)
    models = [load(f, args.best_move) for f in files]
    last, run = models[-1], None
    if args.wandb:
        import wandb

        run = wandb.init(project=args.project, name=f"{name} games", job_type="analysis", config=vars(args))
        run.define_metric("update")
        run.define_metric("*", step_metric="update")
    print(f"{name}: points per deal (standard error)")
    print(f"{'update':>8}{'last v this':>16}{'v greedy':>16}{'v careful':>16}{'scopas/match':>14}")
    for model in models:
        report = full_report(model, SIMPLE, args.deals)
        if model is not last:
            games = play_both_ways(jax.random.PRNGKey(2), last, model, args.deals)
            report["eval/last_v_this"], report["eval/last_v_this_se"] = edge(games)
        cells = [
            f"{report[f'eval/{k}']:+.2f} ({report[f'eval/{k}_se']:.2f})" if f"eval/{k}" in report else "-"
            for k in ("last_v_this", "greedy", "careful")
        ]
        match = report.get("games/scopas_per_match", float("nan"))
        print(f"{model.update:>8}" + "".join(f"{c:>16}" for c in cells) + f"{match:>14.1f}", flush=True)
        if run:
            samples = [replay.play(model, rival, seed) for rival in (model, SIMPLE[-1]) for seed in (1, 2)]
            run.log(report | {"update": model.update, "samples/games": wandb.Html(replay.page(samples), inject=False)})
    print(f"\n{last.name}")
    show(report)
    if run:
        run.finish()


if __name__ == "__main__":
    main()
