import base64
import io
import json
import threading
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pytest

from scopai import dashboard, engine
from scopai.models import BASELINES
from scopai.table import Seat, Table

EVIL = "</script><img src=x onerror=alert(1)>"


@pytest.fixture(scope="module")
def games(tmp_path_factory):
    """A real match with one person, saved by the game itself, and a broken file."""
    folder = tmp_path_factory.mktemp("runs") / "games"
    careful = BASELINES["careful"]
    seats = [Seat(EVIL), Seat("AI 1", careful), Seat("Gino", careful), Seat("AI 3", careful)]
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("scopai.table.version", lambda: "v1.0.1")
    table = Table(seats, 3, 21, folder / "20261229-120000-abcd.json")
    for deal in (1, 2):
        while not table.deal_over:
            table.play(0, table.view(0)["options"][0]["action"], len(table.actions))
        if deal == 1:
            table.next_deal(0)
    table.flag(0, 2, 7, EVIL)
    monkeypatch.undo()
    (folder / "20261230-120000-dcba.json").write_text('{"half')
    (folder.parent / "table.json").write_text('{"code": "1234"}')
    return folder


@pytest.fixture(scope="module")
def ask(games):
    password, mark = dashboard.new_password()
    server = dashboard.serve(games, mark, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(path, word=password):
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}{path}")
        if word is not None:
            request.add_header("Authorization", "Basic " + base64.b64encode(f"me:{word}".encode()).decode())
        try:
            with urllib.request.urlopen(request) as answer:
                return answer.status, answer.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()

    yield get
    server.shutdown()


def test_counts(games):
    good, bad = dashboard.summaries(games)
    assert bad == ["20261230-120000-dcba.json"] and len(good) == 1
    assert (good[0]["deals"], good[0]["by_people"], good[0]["flags"]) == (2, 20, 1)
    assert good[0]["score"] == json.loads((games / "20261229-120000-abcd.json").read_text())["deals"][1]["score"]


def test_nothing_without_the_password(ask):
    for path in ("/", "/dashboard", "/dashboard/games.zip", "/dashboard/replay/20261229-120000-abcd", "/nowhere"):
        for word in (None, "", "wrong", "é"):
            status, body = ask(path, word)
            assert status == 401 and body == b"Password needed."


def test_closed_until_there_is_a_password(games):
    server = dashboard.serve(games, "", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    request = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/dashboard")
    request.add_header("Authorization", "Basic " + base64.b64encode(b"me:").decode())
    with pytest.raises(urllib.error.HTTPError, match="503"):
        urllib.request.urlopen(request)
    server.shutdown()


def test_download_has_every_file_unchanged(ask, games):
    status, body = ask("/dashboard/games.zip")
    files = zipfile.ZipFile(io.BytesIO(body))
    assert status == 200 and files.namelist() == [f"games/{p.name}" for p in sorted(games.glob("*.json"))]
    assert all(files.read(name) == (games.parent / name).read_bytes() for name in files.namelist())
    assert ask("/dashboard/games/20261229-120000-abcd.json")[1] == (games / "20261229-120000-abcd.json").read_bytes()


def test_only_saved_games_can_be_read(ask):
    for name in ("../table", "..%2Ftable", "table", "*", "", "20261229-120000-abcd/../../table"):
        assert ask(f"/dashboard/games/{name}.json")[0] == 404
        assert ask(f"/dashboard/replay/{name}")[0] in (404, 200) and b"1234" not in ask(f"/dashboard/replay/{name}")[1]


def test_replay_matches_the_saved_deals(ask, games):
    status, body = ask("/dashboard/replay/20261229-120000-abcd")
    text = body.decode()
    shown = json.loads(text.split("const G=", 1)[1].split(";\n", 1)[0])
    saved = json.loads((games / "20261229-120000-abcd.json").read_text())["deals"]
    assert status == 200 and [g["points"] for g in shown] == [d["points"] for d in saved]
    for g, d in zip(shown, saved):
        end = np.array(g["positions"][40])
        assert [np.flatnonzero(end == engine.CAPTURED + t).tolist() for t in (0, 1)] == d["piles"]
    assert shown[1]["moves"][6]["notes"] == [f"Flagged by {EVIL}: {EVIL}"]


def test_names_cannot_run_code(ask):
    for path in ("/dashboard", "/dashboard/replay/20261229-120000-abcd"):
        assert b"<img" not in ask(path)[1]


def test_the_version_is_saved_and_shown(ask, games, monkeypatch):
    saved = json.loads((games / "20261229-120000-abcd.json").read_text())
    assert saved["version"] == "v1.0.1"
    monkeypatch.setattr(dashboard, "version", lambda: "v1.0.2")
    page = ask("/dashboard")[1].decode()
    assert "The server runs v1.0.2" in page and "<small>v1.0.1 · " in page
    assert "<p>Version v1.0.1</p>" in ask("/dashboard/replay/20261229-120000-abcd")[1].decode()


def test_the_ai_can_be_told_from_people(ask):
    page = ask("/dashboard")[1].decode()
    assert '<span class="ai">Gino (AI)</span>' in page and '<span class="ai">AI 1</span>' in page
    assert '"Gino (AI)"' in ask("/dashboard/replay/20261229-120000-abcd")[1].decode()


def test_older_games_say_that_it_was_not_saved(games, tmp_path):
    old = json.loads((games / "20261229-120000-abcd.json").read_text())
    del old["version"]
    path = tmp_path / "20261228-120000-abcd.json"
    path.write_text(json.dumps(old))
    assert "version not saved" in dashboard.overview(tmp_path)
    assert "<p>Version not saved</p>" in dashboard.replay_page(path)
