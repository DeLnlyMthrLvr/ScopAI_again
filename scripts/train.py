"""Train on the full game, save checkpoints and log progress.

    python scripts/train.py --out runs/first --updates 2000 --envs 4096 --wandb

Log in once with `wandb login` before using --wandb. With --hours the run ends on
time however fast the machine is. With --resume it continues from the last
checkpoint in --out; the time already used counts towards --hours. --start-from
begins a new run with the network of an earlier one, usually with a lower --lr.
--mixed also plays with simulated people and with the network of --start-from, and
measures against both.
"""
import argparse
import pickle
import time
from pathlib import Path

import jax

from scopai import engine, exam, mixed, people, ppo, replay
from scopai.models import find, from_params, load
from scopai.stats import full_report

SAMPLES = (1, 2)  # the same two deals at every checkpoint, so that play can be compared


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="folder for checkpoints")
    parser.add_argument("--updates", type=int, help="default 2000, or no limit with --hours")
    parser.add_argument("--hours", type=float, help="train for this long, evaluation included; with --updates too, whichever ends first")
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint in --out")
    parser.add_argument("--envs", type=int, default=4096, help="deals played in parallel")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--entropy", type=float, default=0.02, help="entropy bonus at the start")
    parser.add_argument("--mixed", action="store_true", help="tables with simulated people, needs --start-from")
    parser.add_argument("--people", type=Path, default=Path("runs/people.json"), help="weights of fit_people.py, if there are any")
    parser.add_argument("--must-gain", type=float, metavar="POINTS", help="with --mixed: stop early if the gain against people is smaller after --by hours")
    parser.add_argument("--by", type=float, default=1.0)
    parser.add_argument("--critic-first", type=int, default=0, help="updates in which only the critic learns")
    parser.add_argument("--start-from", metavar="MODEL", help="checkpoint, folder or wandb:RUN_ID")
    parser.add_argument("--rival", metavar="NAME=MODEL", action="append", default=[], help="also evaluate against this one")
    parser.add_argument("--every", type=int, default=100, help="updates between checkpoints and evaluations")
    parser.add_argument("--log-every", type=int, default=10, help="updates between training logs")
    parser.add_argument("--eval-deals", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    parser.add_argument("--project", default="scopai")
    parser.add_argument("--name", help="run name, default: name of the --out folder")
    parser.add_argument("--no-upload", action="store_true", help="keep checkpoints local")
    args = parser.parse_args()
    if args.every % args.log_every:
        parser.error("--every must be a multiple of --log-every")
    if not all(name.isidentifier() and model for name, _, model in (r.partition("=") for r in args.rival)):
        parser.error("--rival needs NAME=MODEL")
    if args.mixed and not args.start_from:
        parser.error("--mixed needs --start-from")
    return args


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = ppo.Config(envs=args.envs, width=args.width, lr=args.lr, entropy=args.entropy, critic_first=args.critic_first, mixed=args.mixed)
    rivals = [load("greedy"), load("careful")]
    for rival in args.rival:
        name, _, model = rival.partition("=")
        rivals.append(load(model)._replace(name=name))
    print(jax.devices(), cfg, flush=True)

    limit = args.updates or (None if args.hours else 2000)
    args.updates = limit or 10**9
    saved = None
    files = sorted(args.out.glob("[0-9]*.pkl"))
    if args.resume and files:
        with open(files[-1], "rb") as f:
            saved = pickle.load(f)  # our own file, written by save() below
        if {"critic_first": 0, "mixed": False} | saved["config"] != cfg._asdict():
            raise SystemExit(f"{files[-1]} was trained with other settings: {saved['config']}")
        print(f"continuing from {files[-1]}", flush=True)
    start = saved["state"] if saved else None
    if args.start_from and not saved:
        with open(find(args.start_from), "rb") as f:
            start = ppo.continue_from(pickle.load(f)["state"], jax.random.PRNGKey(args.seed), cfg)
        print(f"starting from {args.start_from}", flush=True)
    paper = exam.load() if exam.FILE.exists() else None
    others, before = None, {}
    if args.mixed:
        weights = people.load(args.people)
        others = mixed.others(load(args.start_from).params, weights)
        # What the earlier network gets at the same tables, so that gains can be read off.
        before = mixed.report(others.rival, others, args.eval_deals)
        print("before training:", {k: round(v, 3) for k, v in before.items()}, flush=True)
    used = saved["seconds"] if saved else 0.0
    begin = time.time()

    def seconds():
        return used + time.time() - begin

    run = None
    if args.wandb:
        import wandb

        run = wandb.init(
            project=args.project,
            name=args.name or args.out.name,
            id=saved["wandb_id"] if saved else None,
            resume="allow",
            config=cfg._asdict()
            | {"updates": args.updates, "hours": args.hours, "seed": args.seed, "eval_deals": args.eval_deals}
            | {"start_from": args.start_from, "rivals": args.rival}
            | {"device": jax.devices()[0].device_kind},
        )
        run.define_metric("update")
        run.define_metric("*", step_metric="update")

    given_up = []

    progress = None
    if args.hours:

        def progress(update):
            """Share of the run that is over, by time or by updates, whichever is further."""
            if given_up:
                return 1.0
            return min(max(seconds() / (args.hours * 3600), update / limit if limit else 0.0), 1.0)

    clock = {"time": time.time(), "update": saved["state"].update if saved else 0}

    uploads = []  # the latest checkpoint upload

    def save(state):
        path = args.out / f"{state.update:07d}.pkl"
        data = {
            "params": jax.device_get(state.params),
            "state": jax.device_get(state),
            "config": cfg._asdict(),
            "seconds": seconds(),
            "wandb_id": run.id if run else None,
        }
        partial = path.with_suffix(".tmp")
        partial.write_bytes(pickle.dumps(data))
        partial.replace(path)  # never leaves a half-written checkpoint
        if run and not args.no_upload:
            uploads[:] = [run.log_artifact(str(path), name=f"checkpoint-{run.id}", type="model", aliases=["latest", f"update-{state.update}"])]

    def evaluate(state):
        """Scores and game statistics, and sample games to step through."""
        model = from_params(state.params, f"update {state.update}", state.update)
        report = full_report(model, rivals, args.eval_deals)
        if paper:
            lost = exam.mark(model, paper)
            report |= {"eval/exam": float(lost.mean()), "eval/exam_se": float(lost.std() / len(lost) ** 0.5)}
        if others:
            now = mixed.report(state.params, others, args.eval_deals)
            report |= now | {f"gain/{k}": now[f"eval/{k}"] - before[f"eval/{k}"] for k in mixed.EXAMS}
        if run:
            import wandb

            games = [replay.play(model, rival, seed) for rival in (model, rivals[1]) for seed in SAMPLES]
            report["samples/games"] = wandb.Html(replay.page(games), inject=False)
        return report

    def callback(state, info):
        update = state.update
        info = {k: float(v) for k, v in info.items()}  # waits for the device, so the timing is real
        speed = (update - clock["update"]) * cfg.envs / (time.time() - clock["time"])
        data = {"update": update, "deals": update * cfg.envs, "speed/deals_per_second": speed}
        data["hours"] = seconds() / 3600
        data |= {f"train/{k}": v for k, v in info.items()}
        line = f"update {update}  {speed:.0f} deals/s  entropy {info['entropy']:.3f}"
        if update % args.every == 0 or update == args.updates or (progress and progress(update) >= 1):
            save(state)  # first, so that a crash in evaluation loses nothing
            scores = evaluate(state)
            data |= scores
            if others and args.must_gain is not None and not given_up and seconds() > args.by * 3600:
                if scores["gain/people"] < args.must_gain:
                    given_up.append(update)
                    print(f"stopping early: gain against people is only {scores['gain/people']:+.2f}", flush=True)
                args.must_gain = None  # asked once
            line += "".join(f"  {r.name} {scores[f'eval/{r.name}']:+.2f} (se {scores[f'eval/{r.name}_se']:.2f})" for r in rivals)
            line += "".join(f"  gain {k} {scores[f'gain/{k}']:+.2f}" for k in mixed.EXAMS if others)
            line += f"  exam {scores['eval/exam']:.3f}" if paper else ""
            line += f"  scopas/deal {scores['games/scopas_per_deal']:.2f}"
        print(line, flush=True)
        if run:
            run.log(data)
        clock.update(time=time.time(), update=update)  # leaves evaluation time out of the speed

    ppo.train(
        jax.random.PRNGKey(args.seed),
        engine.new_deal,
        cfg,
        args.updates,
        callback,
        args.log_every,
        progress,
        start,
        others,
    )
    if run:
        if uploads and not run.offline:
            uploads[0].wait()  # fails loudly if the last checkpoint did not arrive
            print(f"last checkpoint is safe in W&B: {uploads[0].name}", flush=True)
        run.finish()


if __name__ == "__main__":
    main()
