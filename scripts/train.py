"""Train on the full game and save checkpoints.

    python scripts/train.py --out runs/first --updates 2000 --envs 4096

Prints the training speed, then points per deal against the careful player.
"""
import argparse
import pickle
import time
from pathlib import Path

import jax

from scopai import engine, ppo
from scopai.evaluate import compare
from scopai.players import careful_player, greedy_player

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--updates", type=int, default=2000)
parser.add_argument("--envs", type=int, default=4096)
parser.add_argument("--width", type=int, default=256)
parser.add_argument("--lr", type=float, default=5e-4)
parser.add_argument("--every", type=int, default=100, help="updates between checkpoints")
parser.add_argument("--eval-deals", type=int, default=2048)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

args.out.mkdir(parents=True, exist_ok=True)
cfg = ppo.Config(envs=args.envs, width=args.width, lr=args.lr)
print(jax.devices(), cfg, flush=True)
begin = time.time()


def checkpoint(update, params, info):
    with open(args.out / f"{update:06d}.pkl", "wb") as f:
        pickle.dump({"params": jax.device_get(params), "config": cfg._asdict(), "seed": args.seed}, f)
    seconds = time.time() - begin
    net = ppo.make_player(params)
    scores = []
    for name, rival in (("greedy", greedy_player), ("careful", careful_player)):
        mean, se = compare(jax.random.PRNGKey(1), (net, net), (rival, rival), args.eval_deals)
        scores.append(f"{name} {mean:+.2f} (se {se:.2f})")
    print(f"update {update}  {seconds:.0f}s  {update * args.envs / seconds:.0f} deals/s  " + "  ".join(scores), flush=True)


ppo.train(jax.random.PRNGKey(args.seed), engine.new_deal, cfg, args.updates, checkpoint, args.every)
