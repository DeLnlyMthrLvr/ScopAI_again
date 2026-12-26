"""Train on the full game, save checkpoints and log progress.

    python scripts/train.py --out runs/first --updates 2000 --envs 4096 --wandb

Log in once with `wandb login` before using --wandb.
"""
import argparse
import pickle
import time
from pathlib import Path

import jax

from scopai import engine, ppo
from scopai.evaluate import compare
from scopai.players import careful_player, greedy_player

RIVALS = {"greedy": greedy_player, "careful": careful_player}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="folder for checkpoints")
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--envs", type=int, default=4096, help="deals played in parallel")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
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
    return args


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = ppo.Config(envs=args.envs, width=args.width, lr=args.lr)
    print(jax.devices(), cfg, flush=True)

    run = None
    if args.wandb:
        import wandb

        run = wandb.init(
            project=args.project,
            name=args.name or args.out.name,
            config=cfg._asdict()
            | {"updates": args.updates, "seed": args.seed, "eval_deals": args.eval_deals}
            | {"device": jax.devices()[0].device_kind},
        )
        run.define_metric("update")
        run.define_metric("*", step_metric="update")

    clock = {"time": time.time(), "update": 0}

    def save(update, params):
        path = args.out / f"{update:06d}.pkl"
        with open(path, "wb") as f:
            pickle.dump({"params": jax.device_get(params), "config": cfg._asdict(), "seed": args.seed}, f)
        if run and not args.no_upload:
            run.log_artifact(str(path), name=f"checkpoint-{run.id}", type="model", aliases=["latest", f"update-{update}"])

    def evaluate(params):
        net = ppo.make_player(params)
        scores = {}
        for name, rival in RIVALS.items():
            mean, se = compare(jax.random.PRNGKey(1), (net, net), (rival, rival), args.eval_deals)
            scores |= {f"eval/{name}": float(mean), f"eval/{name}_se": float(se)}
        return scores

    def callback(update, params, info):
        info = {k: float(v) for k, v in info.items()}  # waits for the device, so the timing is real
        speed = (update - clock["update"]) * cfg.envs / (time.time() - clock["time"])
        data = {"update": update, "deals": update * cfg.envs, "speed/deals_per_second": speed}
        data |= {f"train/{k}": v for k, v in info.items()}
        line = f"update {update}  {speed:.0f} deals/s  entropy {info['entropy']:.3f}"
        if update % args.every == 0 or update == args.updates:
            save(update, params)  # first, so that a crash in evaluation loses nothing
            scores = evaluate(params)
            data |= scores
            line += "".join(f"  {n} {scores[f'eval/{n}']:+.2f} (se {scores[f'eval/{n}_se']:.2f})" for n in RIVALS)
        print(line, flush=True)
        if run:
            run.log(data)
        clock.update(time=time.time(), update=update)  # leaves evaluation time out of the speed

    ppo.train(jax.random.PRNGKey(args.seed), engine.new_deal, cfg, args.updates, callback, args.log_every)
    if run:
        run.finish()


if __name__ == "__main__":
    main()
