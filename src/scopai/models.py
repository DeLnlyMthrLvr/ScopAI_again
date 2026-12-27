"""Load players by name: baselines, checkpoint files, or checkpoints in W&B."""
import pickle
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp

from . import ppo
from .players import careful_player, greedy_player, random_player



class Model(NamedTuple):
    """A player with a name. Networks share `act` and differ only in `params`, so
    a new checkpoint does not have to be compiled again."""

    name: str
    act: Callable  # (params, key, observation, legal) -> action
    params: Any = None  # None for baselines
    update: Optional[int] = None

    @property
    def is_network(self):
        return self.params is not None


def _baseline(player):
    return lambda params, key, obs, legal: player(key, obs, legal)


def _sample(params, key, obs, legal):
    return jax.random.categorical(key, ppo.log_policy(params, obs, legal))


def _likeliest(params, key, obs, legal):
    return jnp.argmax(ppo.log_policy(params, obs, legal))


BASELINES = {
    "careful": Model("careful", _baseline(careful_player)),
    "greedy": Model("greedy", _baseline(greedy_player)),
    "random": Model("random", _baseline(random_player)),
}


def from_params(params, name, update=None, best_move=False):
    """A trained network as a player.

    By default it draws moves with the chances it learned, as in training. With
    best_move it always plays the likeliest move, which is easier to predict.
    """
    return Model(name, _likeliest if best_move else _sample, params, update)


def as_players(acts, params):
    """Four players for evaluate.play_deal from two teams, inside a traced function.

    acts and params hold one entry per team. If params[1] is None and the acts are
    the same, both teams are the same player.
    """

    def player(i):
        return lambda key, obs, legal: acts[i](params[i], key, obs, legal)

    a = player(0)
    b = a if acts[0] is acts[1] and params[1] is None else player(1)
    return a, b


def team_params(a, b):
    """Parameters of two models as as_players expects them."""
    return (a.params, None if a.act is b.act and a.params is b.params else b.params)


def load(spec, best_move=False):
    """Find a player. `spec` is one of:

    - a baseline: careful, greedy or random
    - a .pkl file, or a folder of checkpoints (the last one is used)
    - wandb:RUN_ID, wandb:RUN_ID:update-5000 or wandb:ENTITY/PROJECT/ARTIFACT:VERSION

    Checkpoints are pickles, which can run code when opened: load only your own.
    """
    spec = str(spec)
    if spec in BASELINES:
        return BASELINES[spec]
    return _load_file(find(spec), best_move)


def find(spec):
    """The checkpoint file that `spec` means, downloaded if it is in W&B."""
    if str(spec).startswith("wandb:"):
        return download(str(spec).removeprefix("wandb:"))
    path = Path(spec).expanduser()
    if path.is_dir():
        files = checkpoints(path)
        if not files:
            raise FileNotFoundError(f"no checkpoints in {path}")
        path = files[-1]
    if not path.is_file():
        raise FileNotFoundError(f"{spec} is not a baseline ({', '.join(BASELINES)}), a checkpoint or a folder")
    return path


def checkpoints(folder):
    """Checkpoint files of one run, oldest first."""
    return sorted(Path(folder).glob("[0-9]*.pkl"))


def _load_file(path, best_move):
    with open(path, "rb") as f:
        saved = pickle.load(f)
    update = int(saved["state"].update) if saved.get("state") is not None else None
    return from_params(saved["params"], f"{path.resolve().parent.name} {path.stem.lstrip('0') or 0}", update, best_move)


def artifact_name(spec, project="scopai"):
    """Full W&B name for a run id, a run id with version, or a full name."""
    if "/" in spec:
        return spec if ":" in spec else f"{spec}:latest"
    run, _, version = spec.partition(":")
    return f"{project}/checkpoint-{run}:{version or 'latest'}"


def download(spec, folder=Path("runs/downloads")):
    """Fetch a checkpoint from W&B and return the file. Needs `wandb login`."""
    import wandb

    artifact = wandb.Api().artifact(artifact_name(str(spec)), type="model")
    target = Path(folder) / artifact.name.split(":")[0]
    artifact.download(root=str(target))
    names = [f.name for f in artifact.files()]
    return target / next(n for n in names if n.endswith(".pkl"))


def history(spec, count, folder=Path("runs/downloads")):
    """(name of the run, files) for up to `count` checkpoints of one run, evenly
    spread and always with the last one. `spec` is a folder or wandb:RUN_ID."""

    def pick(items):
        if len(items) <= count:
            return items
        return [items[round((i + 1) * len(items) / count) - 1] for i in range(count)]

    if not str(spec).startswith("wandb:"):
        files = checkpoints(spec)
        if not files:
            raise FileNotFoundError(f"no checkpoints in {spec}")
        return Path(spec).name, pick(files)
    import wandb

    name = artifact_name(spec.removeprefix("wandb:")).rsplit(":", 1)[0]
    versions = sorted(wandb.Api().artifacts("model", name), key=lambda a: int(a.version[1:]))
    run = versions[-1].logged_by()
    return run.name if run else name, [download(f"{name}:{a.version}", folder) for a in pick(versions)]
