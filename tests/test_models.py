import pickle
import sys
import types
from pathlib import Path

import jax
import numpy as np
import pytest

from scopai import engine, models
from scopai.ppo import init_params, log_policy


def write_run(folder, updates):
    folder.mkdir(parents=True)
    for u in updates:
        params = jax.device_get(init_params(jax.random.PRNGKey(u), 16))
        state = types.SimpleNamespace(update=u)
        (folder / f"{u:07d}.pkl").write_bytes(pickle.dumps({"params": params, "state": state}))
    return folder


def test_load_by_name_file_and_folder(tmp_path):
    run = write_run(tmp_path / "main1", [500, 1000])
    assert models.load("careful").params is None
    assert models.load(run / "0000500.pkl").name == "main1 500"
    last = models.load(run)
    assert (last.name, last.update) == ("main1 1000", 1000)
    for wrong in ("carefull", tmp_path):
        with pytest.raises(FileNotFoundError):
            models.load(wrong)


def test_best_move_plays_the_likeliest(tmp_path):
    run = write_run(tmp_path / "main1", [1])
    model = models.load(run, best_move=True)
    state = engine.new_deal(jax.random.PRNGKey(0))
    obs, legal = engine.observe(state, 0), engine.legal_actions(state)
    expected = int(np.argmax(log_policy(model.params, obs, legal)))
    assert {int(model.act(model.params, jax.random.PRNGKey(i), obs, legal)) for i in range(5)} == {expected}
    assert legal[expected]


def test_history_is_spread_and_ends_with_the_last(tmp_path):
    run = write_run(tmp_path / "main1", range(1, 8))
    name, files = models.history(run, 3)
    assert name == "main1" and [int(f.stem) for f in files] == [2, 5, 7]
    assert len(models.history(run, 50)[1]) == 7


def test_wandb_names_and_download(tmp_path, monkeypatch):
    assert models.artifact_name("abc") == "scopai/checkpoint-abc:latest"
    assert models.artifact_name("abc:update-500") == "scopai/checkpoint-abc:update-500"
    assert models.artifact_name("me/scopai/checkpoint-abc:v3") == "me/scopai/checkpoint-abc:v3"
    source = write_run(tmp_path / "source", [0, 500, 1000])

    class Artifact:  # the parts of the W&B interface that are used
        def __init__(self, v):
            self.version, self.name, self.file = f"v{v}", f"checkpoint-abc:v{v}", f"{v * 500:07d}.pkl"

        def files(self):
            return [types.SimpleNamespace(name=self.file)]

        def download(self, root):
            Path(root).mkdir(parents=True, exist_ok=True)
            (Path(root) / self.file).write_bytes((source / self.file).read_bytes())

        def logged_by(self):
            return types.SimpleNamespace(name="main1")

    class Api:
        def artifact(self, name, type):
            tag = name.split(":")[1]
            return Artifact(2 if tag == "latest" else int(tag[1:]))

        def artifacts(self, kind, name):
            assert (kind, name) == ("model", "scopai/checkpoint-abc")
            return [Artifact(v) for v in (2, 1, 0)]

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(Api=Api))
    monkeypatch.chdir(tmp_path)
    assert models.load("wandb:abc").update == 1000
    name, files = models.history("wandb:abc", 2)
    assert name == "main1" and [f.name for f in files] == ["0000500.pkl", "0001000.pkl"]
