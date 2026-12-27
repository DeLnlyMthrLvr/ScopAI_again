import json
import random
import threading
import urllib.error
import urllib.request

import jax
import numpy as np
import pytest

from scopai import engine, replay
from scopai.models import BASELINES, from_params
from scopai.ppo import init_params
from scopai.server import Room, saved_secrets, serve
from scopai.table import Seat, Table


@pytest.fixture(scope="module")
def net():
    return from_params(init_params(jax.random.PRNGKey(0), 16), "net")


def hidden_from(table, seat):
    """Cards this seat has no right to know about yet."""
    where = np.asarray(table.state.where)
    return {c for c in range(40) if where[c] < 4 and where[c] != seat}


def cards_in(view):
    """Every card mentioned anywhere in a view, except in the legal moves' numbers."""
    seen = set(view["dealt"])
    for m in view["moves"]:
        seen |= {m["card"], *m["takes"], *m["table"], *m.get("leftovers", [])}
    for o in view["options"]:
        seen |= {o["card"], *o["takes"]}
    return seen


@pytest.mark.parametrize("people", [{0}, {0, 2}, {0, 1}, {0, 1, 3}, {0, 1, 2, 3}])
def test_full_match_with_any_number_of_people(net, tmp_path, people):
    rng = random.Random(len(people))
    seats = [Seat(f"P{i}") if i in people else Seat("ai", net if i % 2 else BASELINES["careful"]) for i in range(4)]
    table = Table(seats, seed=len(people), target=21, save_to=tmp_path / "match.json")
    leaders = [table.leader]
    while table.winner is None:
        if table.deal_over:
            for p in people:
                table.next_deal(p)
            leaders.append(table.leader)
            continue
        for p in people:
            view = table.view(p)
            assert not cards_in(view) & hidden_from(table, p)
            assert view["result"] is None
            assert set(view) == {
                *"seat seats target deal leader turn dealt moves options score result history ready winner".split()
            }
            assert bool(view["options"]) == (table.turn == p)
        assert table.turn in people  # computers never keep people waiting
        view = table.view(table.turn)
        table.play(table.turn, rng.choice(view["options"])["action"], len(view["moves"]))
    assert max(table.score) >= 21 and abs(table.score[0] - table.score[1]) >= 2
    assert table.score[table.winner] == max(table.score)
    assert leaders == [(leaders[0] + i) % 4 for i in range(len(leaders))]

    # The saved file is enough to play every deal again.
    saved = json.loads((tmp_path / "match.json").read_text())
    total = np.zeros(2, int)
    for d in saved["deals"]:
        state = engine.from_hands(np.array(d["hands"]), d["leader"])
        for a in d["actions"]:
            assert bool(engine.legal_actions(state)[a])
            state = engine.step(state, a)
        assert np.asarray(engine.points(state).total).tolist() == d["total"]
        total += d["total"]
    assert total.tolist() == table.score == saved["deals"][-1]["score"]


def test_refuses_wrong_moves(net):
    table = Table([Seat("me"), Seat("a", net), Seat("friend"), Seat("b", net)], seed=1, target=None)
    seat = table.turn
    options = {o["action"] for o in table.view(seat)["options"]}
    t = len(table.moves)
    wrong = next(a for a in range(2504) if a not in options)
    for args in [(seat, wrong, t), (seat, -1, t), (seat, 99999, t), (2 - seat, min(options), t), (seat, min(options), t - 1)]:
        with pytest.raises(ValueError):
            table.play(*args)
    with pytest.raises(ValueError):
        table.next_deal(seat)
    with pytest.raises(ValueError):
        table.review(1)
    assert len(table.moves) == t


def test_everyone_must_be_ready_and_review_has_chances(net):
    table = Table([Seat("me"), Seat("a", net), Seat("friend"), Seat("b", BASELINES["random"])], seed=2)
    while not table.deal_over:
        table.play(table.turn, table.view(table.turn)["options"][0]["action"], len(table.moves))
    if table.winner is None:
        table.next_deal(0)
        assert table.deal_over and table.view(2)["ready"] == [0]
    assert not any("chances" in m for m in table.review(1)["moves"])  # only in dev mode
    for move in table.review(1, with_model=True)["moves"]:
        if move["seat"] == 3:
            assert "chances" not in move  # a simple player has none
        else:  # people are compared with the trained model
            assert move["model"] == "net" and abs(sum(move["chances"]) - 1) < 0.02


def test_aids_only_for_somebody_alone_with_computers(net):
    shared = Table([Seat("me"), Seat("a", net), Seat("friend"), Seat("b", net)], seed=2)
    assert shared.aids(0) is None and shared.aids(2) is None
    alone = Table([Seat("me"), Seat("a", net), Seat("b", net), Seat("c", net)], seed=2)
    aids, view = alone.aids(0), alone.view(0)
    assert sorted(sum(aids["hands"], [])) == sorted(np.flatnonzero(np.asarray(alone.state.where) < 4).tolist())
    assert set(aids["chances"]) == {o["action"] for o in view["options"]}
    assert abs(sum(aids["chances"].values()) - 1) < 0.02
    assert "aids" not in view and alone.aids(1) is None


def test_flags_are_saved(net, tmp_path):
    table = Table([Seat("me"), Seat("a", net), Seat("b", net), Seat("c", net)], 3, None, tmp_path / "m.json")
    with pytest.raises(ValueError):
        table.flag(0, 1, 5)  # the deal is not over
    while not table.deal_over:
        table.play(0, table.view(0)["options"][0]["action"], len(table.moves))
    table.flag(0, 1, 5, "first")
    table.flag(0, 1, 5, "better note")
    assert json.loads((tmp_path / "m.json").read_text())["flags"] == [
        {"deal": 1, "move": 5, "note": "better note", "by": "me"}
    ]


def test_names_cannot_break_the_replay_page():
    assert "</script><b>" not in replay.page([{"names": ["</script><b>x"]}])


def request(link, path, body=None, key=None):
    base, own = link.split("/s/")
    r = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode())
    r.add_header("X-Seat-Key", own if key is None else key)
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r) as answer:
        return answer.read().decode()


@pytest.fixture
def room(tmp_path):
    room = Room(games=tmp_path, code="0042")
    server = serve(room, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield room
    server.shutdown()
    server.server_close()


def refused(*args, **kw):
    with pytest.raises(urllib.error.HTTPError) as error:
        request(*args, **kw)
    return error.value.code


def test_server_keeps_seats_apart(room, tmp_path):
    host, _, friend, _ = room.links
    assert refused(host, "/api/state", key="wrong") == 403
    assert refused(host, "/api/state", key="") == 403
    for path, body in (("/api/start", {}), ("/api/setup", {"target": 11}), ("/api/end", {})):
        assert refused(friend, path, body) == 403  # only the host
    assert refused(host, "/api/setup", {"people": [False] * 4}) == 400
    request(host, "/api/setup", {"people": [True, False, True, False], "target": None})
    request(friend, "/api/name", {"name": "  B  "})
    request(host, "/api/start", {})
    mine, theirs = (json.loads(request(k, "/api/state")) for k in (host, friend))
    assert not set(mine["table"]["dealt"]) & set(theirs["table"]["dealt"])
    assert mine["names"][2] == "B"
    assert "keys" not in theirs  # a guest cannot open other seats
    assert json.loads(request(room.links[1], "/api/state"))["table"] is None
    assert theirs["here"] == [True, False, True, False]  # who has opened their link
    opened = request(friend, "/s/" + room.keys[2])
    assert "<title>Scopone</title>" in opened and not any(k in opened for k in [*room.keys, room.code])
    assert refused(host, "/api/review?deal=1") == 400
    while not room.table.deal_over:
        link = room.links[room.table.turn]
        view = json.loads(request(link, "/api/state"))["table"]
        request(link, "/api/play", {"action": view["options"][0]["action"], "t": len(view["moves"])})
    assert len(json.loads(request(friend, "/api/review?deal=1"))["moves"]) == 40
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_dev_mode_needs_the_code(room):
    host, _, friend, _ = room.links
    state = json.loads(request(host, "/api/state"))
    assert not state["dev"] and "players" not in state and room.code not in json.dumps(state)
    assert refused(host, "/api/setup", {"models": ["random"] * 4}) == 403
    assert refused(host, "/api/dev", {"on": True}) == 400
    request(host, "/api/dev", {"on": True, "code": "0042"})
    assert refused(host, "/api/setup", {"models": ["/etc/passwd"] * 4}) == 400  # only models on offer
    request(host, "/api/setup", {"models": ["random"] * 4})
    request(host, "/api/start", {})
    state = json.loads(request(host, "/api/state"))
    assert state["table"]["aids"]["hands"] and state["table"]["models"] == [None, "random", "random", "random"]
    # Another person at the table: no open hands, even with the code.
    request(host, "/api/setup", {"people": [True, False, True, False]})
    request(host, "/api/start", {})
    request(friend, "/api/dev", {"on": True, "code": "0042"})
    for link in (host, friend):
        assert json.loads(request(link, "/api/state"))["table"]["aids"] is None
    # Off and on again needs no code; without it everything is hidden.
    request(host, "/api/dev", {"on": False})
    assert "aids" not in json.loads(request(host, "/api/state"))["table"]
    request(host, "/api/dev", {"on": True})


def test_dev_code_cannot_be_guessed(room):
    guest = room.links[1]
    for i in range(5):
        assert refused(guest, "/api/dev", {"on": True, "code": f"{i + 1000}"}) == 400
    assert refused(guest, "/api/dev", {"on": True, "code": "0042"}) == 400  # even the right one has to wait
    assert not room.dev
    room.locked_until = 0
    request(guest, "/api/dev", {"on": True, "code": "0042"})


def test_links_and_code_stay_the_same(tmp_path):
    path = tmp_path / "runs" / "table.json"
    first = saved_secrets(path)
    assert saved_secrets(path) == first and path.stat().st_mode & 0o077 == 0
    assert len(first["code"]) == 4 and saved_secrets(path, renew=True)["keys"] != first["keys"]
