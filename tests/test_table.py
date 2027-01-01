import json
import random
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import jax
import numpy as np
import pytest

from scopai import engine, replay, server
from scopai.models import BASELINES, from_params
from scopai.ppo import init_params
from scopai.server import ABANDONED_AFTER, AI_NAMES, AWAY_AFTER, IDLE_AFTER, MAX_TABLES, Closed, House, saved_codes, serve
from scopai.table import Seat, Table
from scopai.version import version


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


def play_at_random(seed):
    """Four people who choose at random, up to the first choice in the last round."""
    rng = random.Random(seed)
    table = Table([Seat(f"P{i}") for i in range(4)], seed, target=None)
    while not table.deal_over:
        options = table.view(table.turn)["options"]
        if len(table.moves) >= 36:
            break
        table.play(table.turn, rng.choice(options)["action"], len(table.moves))
    return table


def test_last_cards_play_themselves():
    table = play_at_random(0)
    assert table.deal_over
    assert [bool(m.get("auto")) for m in table.moves] == [False] * 36 + [True] * 4


def test_last_card_that_can_capture_in_several_ways_is_chosen():
    table = play_at_random(147)
    seat, t = table.turn, len(table.moves)
    options = table.view(seat)["options"]
    assert t >= 36 and len(options) > 1 and len({o["card"] for o in options}) == 1
    table.play(seat, options[-1]["action"], t)
    assert not table.moves[t].get("auto") and table.moves[t]["takes"] == options[-1]["takes"]
    assert table.deal_over and all(m["auto"] for m in table.moves[t + 1 :])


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
    assert "aids" not in view and alone.aids(1) is None


def test_advice_uses_only_what_the_seat_knows(net):
    table = Table([Seat("me"), Seat("a", net), Seat("friend"), Seat("b", net)], seed=4)
    seat = table.turn
    advice = table.advice(seat)
    assert set(advice) == {o["action"] for o in table.view(seat)["options"]}
    assert abs(sum(advice.values()) - 1) < 0.02
    assert table.advice(2 - seat) == {}  # not this person's turn
    # Deal the hidden cards differently: the advice stays exactly the same.
    where = np.asarray(table.state.where).copy()
    hidden = np.flatnonzero((where < 4) & (where != seat))
    where[hidden] = np.random.default_rng(0).permutation(where[hidden])
    assert (where != np.asarray(table.state.where)).any()
    table.state, table._advice = table.state._replace(where=jax.numpy.asarray(where)), (None, None)
    assert table.advice(seat) == advice


def test_flags_are_saved(net, tmp_path):
    table = Table([Seat("me"), Seat("a", net), Seat("b", net), Seat("c", net)], 3, None, tmp_path / "m.json")
    with pytest.raises(ValueError):
        table.flag(0, 1, 5)  # the deal is not over
    while not table.deal_over:
        table.play(0, table.view(0)["options"][0]["action"], len(table.moves))
    table.flag(0, 1, 5, "first")
    assert table.finished[0]["advised"] == []
    table.flag(0, 1, 5, "better note")
    assert json.loads((tmp_path / "m.json").read_text())["flags"] == [
        {"deal": 1, "move": 5, "note": "better note", "by": "me"}
    ]


def test_names_cannot_break_the_replay_page():
    assert "</script><b>" not in replay.page([{"names": ["</script><b>x"]}])


class Phone:
    """One browser: joins, keeps its key and sends requests over HTTP."""

    def __init__(self, server, name=None, code="KXRT"):
        self.url, self.key = server.address, ""
        if name:
            self.key = self("join", code=code, name=name)["key"]

    def __call__(self, path, **body):
        r = urllib.request.Request(f"{self.url}/api/{path}", data=json.dumps({"key": self.key, **body}).encode())
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r) as answer:
            return json.loads(answer.read())

    def refused(self, path, **body):
        with pytest.raises(urllib.error.HTTPError) as error:
            self(path, **body)
        return error.value.code


@pytest.fixture
def house(tmp_path):
    house = House(games=tmp_path, code="0042", secret="s" * 32)
    house.server = serve(house, port=0)
    threading.Thread(target=house.server.serve_forever, daemon=True).start()
    yield house
    house.server.shutdown()
    house.server.server_close()


@pytest.fixture
def room(house):
    room = house._open("KXRT")
    room.server = house.server
    return room


def test_joining_with_the_match_code(room):
    stranger = Phone(room.server)
    assert stranger.refused("state") == 403
    assert stranger.refused("join", code="AAAA", name="X") == 400
    assert stranger.refused("join", code="KXRT", name="  ") == 400
    a, b = Phone(room.server, "  Anna  "), Phone(room.server, "Bruno", code=" kxrt ")
    state = a("state")
    assert state["names"] == ["Anna", "AI", "Bruno", "AI"]  # the second one is the partner
    assert state["you"] == 0 and b("state")["you"] == 2 and a.key != b.key
    assert b.key not in json.dumps(state) and a.key not in json.dumps(state) and room.shared.code not in json.dumps(state)
    assert stranger.refused("join", code="KXRT", name="anna") == 400  # she is here
    assert b.refused("name", name="ANNA") == 400
    b("sit", seat=1)
    assert a("state")["names"] == ["Anna", "Bruno", "AI", "AI"]
    assert b.refused("sit", seat=0) == 400 and b.refused("free", seat=0) == 400
    Phone(room.server, "Carla"), Phone(room.server, "Dario")
    assert stranger.refused("join", code="KXRT", name="Elena") == 400  # full
    b("leave")
    assert b.refused("state") == 403
    Phone(room.server, "Elena")


def test_coming_back_with_the_same_name(room):
    a, b = Phone(room.server, "Anna"), Phone(room.server, "Bruno")
    a("start")
    dealt = b("state")["table"]["dealt"]
    assert a.refused("free", seat=2) == 400 and a.refused("start") == 400 and a.refused("sit", seat=1) == 400
    late = Phone(room.server, "Carla")  # during a match: joins, but sees nothing of it
    assert late("state")["table"] is None and late("state")["playing"]
    assert late.refused("review", deal=1) == 400 and late.refused("play", action=0, t=0) == 400
    assert late.refused("end") == 400
    room.people[2].seen -= AWAY_AFTER + 1
    again = Phone(room.server, "bruno")
    assert again("state")["table"]["dealt"] == dealt
    assert b.refused("state") == 403  # the old page is out
    a("end")
    room.people[2].seen -= AWAY_AFTER + 1
    a("free", seat=2)
    assert again.refused("state") == 403


def test_same_phone_can_ask_again(room):
    a = Phone(room.server)
    first = a("join", code="KXRT", name="Anna", phone="abc")  # imagine that this answer got lost
    again = a("join", code="KXRT", name="Anna", phone="abc")
    assert again["you"] == first["you"] and again["key"] == first["key"]
    assert a.refused("join", code="KXRT", name="Anna", phone="other") == 400
    assert a.refused("join", code="KXRT", name="Anna") == 400
    assert sum(first["people"]) == sum(again["people"]) == 1


def test_connection_log_has_no_secrets(room, tmp_path):
    a = Phone(room.server, "Anna")
    room.shared.log_file = tmp_path / "game.log"
    a("state", notes=["/api/state no answer\nfake line"])
    a("start")
    text = room.shared.log_file.read_text()
    assert "no answer fake line" in text and "new match" in text
    assert a.key not in text and "KXRT" not in text and "0042" not in text


def test_an_abandoned_match_gives_way(room):
    a = Phone(room.server, "Anna")
    a("start")
    late = Phone(room.server, "Bruno")
    assert late.refused("start") == 400
    room.people[0].seen -= ABANDONED_AFTER + 1
    assert not late("state")["playing"]
    assert a("state")["table"] and late("state")["playing"]  # she came back in time
    room.people[0].seen -= ABANDONED_AFTER + 1
    late("free", seat=0)
    assert a.refused("state") == 403
    assert late("start")["table"]


def test_server_keeps_seats_apart(room, tmp_path):
    a, b = Phone(room.server, "A"), Phone(room.server, "B")
    a("setup", target=None)
    a("start")
    mine, theirs = a("state"), b("state")
    assert not set(mine["table"]["dealt"]) & set(theirs["table"]["dealt"])
    assert theirs["here"] == [True, False, True, False]
    assert a.refused("review", deal=1) == 400
    phones = {0: a, 2: b}
    while not room.table.deal_over:
        phone = phones[room.table.turn]
        view = phone("state")["table"]
        phone("play", action=view["options"][0]["action"], t=len(view["moves"]))
    assert len(b("review", deal=1)["moves"]) == 40
    assert len(list(tmp_path.glob("*.json"))) == 1
    b("start")  # anybody can deal the next match


def test_dev_mode_needs_the_code(room):
    a = Phone(room.server, "A")
    state = a("state")
    assert not state["dev"] and "players" not in state and "version" not in state and "0042" not in json.dumps(state)
    assert a.refused("setup", models=["random"] * 4) == 403
    assert a.refused("dev", on=True) == 400
    assert a("dev", on=True, code="0042")["version"] == version()
    assert a.refused("setup", models=["/etc/passwd"] * 4) == 400  # only models on offer
    a("setup", models=["random"] * 4)
    state = a("start")
    assert state["table"]["aids"]["hands"] and state["table"]["models"] == [None, "random", "random", "random"]
    # Another person at the table: no open hands, even with the code.
    a("end")
    b = Phone(room.server, "B")
    a("start")
    b("dev", on=True, code="0042")
    assert a("state")["table"]["aids"] is None and b("state")["table"]["aids"] is None
    # Off and on again needs no code; without it everything is hidden.
    assert (a("state")["table"]["chances"] == {}) and "chances" in b("state")["table"]  # simple players give no advice
    a("dev", on=False)
    assert "aids" not in a("state")["table"]
    a("dev", on=True)


def test_codes_cannot_be_guessed(house, room):
    guest = Phone(room.server, "Guest")
    for i in range(5):
        assert guest.refused("dev", on=True, code=f"{i + 1000}") == 400
    assert guest.refused("dev", on=True, code="0042") == 400  # even the right one has to wait
    room.shared.dev_lock.until = 0
    guest("dev", on=True, code="0042")
    stranger = Phone(room.server)
    for i in range(8):
        assert stranger.refused("join", code=f"{i + 1000}", name="X") == 400
    assert stranger.refused("join", code="KXRT", name="X") == 400
    house.join_lock.until = 0
    Phone(room.server, "X")


def test_codes_stay_the_same(tmp_path):
    path = tmp_path / "runs" / "table.json"
    first = saved_codes(path)
    assert saved_codes(path) == first and path.stat().st_mode & 0o077 == 0
    path.write_text(json.dumps({"match": "KXRT", "code": "1234"}))  # written by an older version
    assert saved_codes(path)["code"] == "1234" and len(saved_codes(path)["secret"]) == 32


def test_every_phone_can_open_its_own_table(house):
    a, b, c = (Phone(house.server) for _ in range(3))
    mine = {}
    for phone, mark in ((a, "phone-a"), (b, "phone-b")):
        mine[mark] = phone("new", name="Anna", phone=mark)  # the same name is fine at different tables
        phone.key = mine[mark]["key"]
        assert mine[mark]["you"] == 0
        phone("start")
    codes = [m["code"] for m in mine.values()]
    assert len(set(codes)) == 2 and set(house.rooms) == set(codes)
    assert a("state")["table"]["dealt"] != b("state")["table"]["dealt"]
    assert codes[1] not in json.dumps(a("state"))  # one table knows nothing of another
    c.key = c("join", code=codes[0], name="Carla", phone="phone-c")["key"]
    assert a("state")["names"][2] == "Carla" and b("state")["names"][2] == "AI"
    a("end")
    assert b("state")["table"]
    # Opening another table leaves the old one, which disappears once it is empty.
    b.key = b("new", name="Bruno", phone="phone-b")["key"]
    assert codes[1] not in house.rooms and len(house.rooms) == 2
    b("leave")
    assert set(house.rooms) == {codes[0]}


def test_tables_come_back_after_a_restart(house, tmp_path):
    a = Phone(house.server)
    old = a("new", name="Anna", phone="phone-a")
    later = House(games=tmp_path, code="0042", secret=house.secret)
    with pytest.raises(ValueError):
        later.join(old["code"], "Anna")  # nobody can open a table with a code of choice
    with pytest.raises(ValueError):
        later.join("KXRT", "Anna", ticket=old["ticket"])
    b = later.join(old["code"], "Bruno", 2, "phone-b", house.ticket(old["code"]))
    a = later.join(old["code"], "Anna", 0, "phone-a", old["ticket"])
    assert a["code"] == b["code"] == old["code"] and a["you"] == 0 and b["you"] == 2
    assert a["names"] == ["Anna", "AI", "Bruno", "AI"]


def test_forgotten_tables_are_cleared(house):
    for i in range(MAX_TABLES):
        house.new(f"P{i}")
    with pytest.raises(ValueError):
        house.new("one more")
    first = next(iter(house.rooms.values()))
    first.people[0].seen -= 60
    house.new("one more")
    assert first.code not in house.rooms and len(house.rooms) == MAX_TABLES


def test_every_visit_needs_the_dev_code(house):
    a, phone, monday, tuesday = Phone(house.server), "0123456789abcdef", "monday-visit-0000", "tuesday-visit-000"
    a.key = a("new", name="Anna", phone=phone, visit=monday)["key"]
    assert not a("state", visit=monday)["unlocked"]
    assert a("dev", on=True, code="0042", visit=monday)["dev"]
    assert a("state", visit=monday)["dev"]
    # Not again at the next table.
    a.key = a("new", name="Anna", phone=phone, visit=monday)["key"]
    state = a("state", visit=monday)
    assert state["unlocked"] and not state["dev"]
    a("dev", on=True, visit=monday)
    # The game opened anew, with the same seat: dev mode is off and locked.
    state = a("state", visit=tuesday)
    assert not state["unlocked"] and not state["dev"] and "players" not in state
    assert a.refused("dev", on=True, visit=tuesday) == 400
    assert a("dev", on=True, code="0042", visit=tuesday)["dev"]


def test_a_match_without_cards_is_closed(house, tmp_path):
    anna, bruno, cleo = Phone(house.server), Phone(house.server), Phone(house.server)
    code = anna("new", name="Anna")
    anna.key = code["key"]
    bruno.key = bruno("join", code=code["code"], name="Bruno")["key"]
    room = house.find(anna.key)
    room.set_up(0, {"target": 21})
    table = _started(room)
    cleo.key = cleo("join", code=code["code"], name="Cleo")["key"]  # looks on, plays the next match
    while not table.deal_over:
        seat = table.turn
        table.play(seat, table.view(seat)["options"][0]["action"], len(table.actions))
    table.next_deal(0)
    table.next_deal(room.people.index(room.people[2]))
    assert not anna("state")["closing"]
    room.played_at -= IDLE_AFTER - 30
    house.close_idle()
    assert anna("state")["closing"] and house.find(anna.key) is room  # a warning first
    room.played_at -= 60
    house.close_idle()
    assert code["code"] not in house.rooms and table.ended == "nobody played"
    for phone in (anna, bruno, cleo):
        assert phone.refused("state") == 410
    with pytest.raises(Closed, match=f"you {table.score[0]}, they {table.score[1]}"):
        house.find(anna.key)
    saved = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert saved["ended"] == "nobody played" and len(saved["deals"]) == 1


def _started(room):
    room.start()
    return room.table


def test_only_a_running_match_is_closed(house, monkeypatch):
    a = Phone(house.server)
    a.key = a("new", name="Anna")["key"]
    room = house.find(a.key)
    room.played_at = -1e9
    house.close_idle()
    assert house.find(a.key) is room  # people who wait at the table for friends
    a("setup", target=None)
    table = _started(room)
    assert room.quiet < 5
    table.play(0, table.view(0)["options"][0]["action"], len(table.actions))
    room.played_at -= IDLE_AFTER + 1
    assert room.quiet < 5  # a card starts the time again
    while not table.deal_over:
        table.play(0, table.view(0)["options"][0]["action"], len(table.actions))
    room.played_at -= IDLE_AFTER + 1
    house.close_idle()
    assert house.find(a.key) is room and a("state")["table"]["winner"] is not None  # over already


def test_the_ai_players_have_names(house):
    a = Phone(house.server)
    a.key = a("new", name="gino Rossi")["key"]
    seen = set()
    for _ in range(12):
        seats = a("start")["table"]["seats"]
        names = [s["name"] for s in seats]
        assert [s["computer"] for s in seats] == [False, True, True, True]  # these get the robot picture
        assert len(set(names)) == 4 and set(names[1:]) <= set(AI_NAMES) - {"Gino"}
        seen |= set(names[1:])
        a("end")
    assert len(seen) > 8


def test_avatars(room):
    one, two, *_ = [name for name in server.AVATARS if name != "robot"]
    a, b = Phone(room.server, "Anna"), Phone(room.server)
    answer = b("join", code="KXRT", name="Bruno", avatar=two)
    b.key = answer["key"]
    assert answer["avatars"] == [None, None, two, None]  # an old page sends none
    assert a("avatar", avatar=one)["avatars"] == [one, None, two, None]
    for wrong in ("robot", "gone", "../icon", 5, True, None, [one]):  # the letter instead, never an error
        assert a("avatar", avatar=wrong)["avatars"] == [None, None, two, None]
    assert Phone(room.server)("new", name="Carla", avatar=one)["avatars"][0] == one


def test_the_folder_decides_which_avatars_there_are(tmp_path, monkeypatch):
    assert server.AVATARS["robot"].startswith("robot.")
    (tmp_path / "avatars").mkdir()
    for name in ("10-zebra.png", "02-box-box.webp", "robot.webp", ".DS_Store", "no spaces here.webp", "notes.txt"):
        (tmp_path / "avatars" / name).touch()
    monkeypatch.setattr(server, "ART", tmp_path)
    assert list(server.avatars().items()) == [("box-box", "02-box-box.webp"), ("zebra", "10-zebra.png"), ("robot", "robot.webp")]


def test_reactions_at_any_time_of_a_match(room, monkeypatch):
    now = [time.monotonic()]
    monkeypatch.setattr(server.time, "monotonic", lambda: now[0])
    a, b = Phone(room.server, "Anna"), Phone(room.server, "Bruno")
    assert a.refused("react", what=1) == 400  # no match yet
    a("setup", target=None)
    a("start")
    assert a("state")["reactions"] == [None] * 4
    for wrong in (-1, server.REACTIONS, "1", True, None):
        assert a.refused("react", what=wrong) == 400
    a("react", what=2)  # before the first card already
    assert b("state")["reactions"] == [[1, 2], None, None, None]
    assert a.refused("react", what=3) == 400  # one at a time
    now[0] += server.REACT_EVERY
    a("react", what=3)
    b("react", what=0)
    assert a("state")["reactions"] == [[2, 3], None, [3, 0], None]
    now[0] += server.REACTION_LASTS
    assert a("state")["reactions"] == [None] * 4
    phones = {0: a, 2: b}
    while not room.table.deal_over:
        phone = phones[room.table.turn]
        view = phone("state")["table"]
        phone("play", action=view["options"][0]["action"], t=len(view["moves"]))
        now[0] += server.REACT_EVERY
        phone("react", what=11)
    late = Phone(room.server, "Carla")
    assert late.refused("react", what=1) == 400 and "reactions" not in late("state")


def test_one_reaction_needs_dev_mode(room):
    a, b = Phone(room.server, "Anna"), Phone(room.server, "Bruno")
    a("setup", target=None)
    a("start")
    assert a.refused("react", what="diocane") == 403
    a("dev", on=True, code="0042")
    a("react", what="diocane")
    assert b("state")["reactions"][0] == [1, "diocane"]  # everybody sees it
    assert b.refused("react", what="diocane") == 403


def test_the_tutorial_teaches_the_rules_of_the_game():
    page = (Path(server.__file__).parent / "game.html").read_text(encoding="utf-8")
    found = re.findall(r"hand:(\d+),table:\[([\d,]+)\],take:\[([\d,]*)\](,\w+:true)?", page)
    assert len(found) == 6
    numbers = lambda text: [int(x) for x in text.split(",") if x]
    for hand, table, take, extra in found:
        hand, table, take = int(hand), numbers(table), numbers(take)
        where = np.full(40, engine.CAPTURED)
        where[table], where[hand] = engine.TABLE, 0
        state = engine.from_hands(where)
        actions = np.flatnonzero(engine.legal_actions(state))
        assert len(actions) == 1  # exactly one right answer
        after = engine.step(state, int(actions[0]))
        left = set(np.flatnonzero(np.asarray(after.where) == engine.TABLE).tolist())
        assert left == (set(table) - set(take) if take else {*table, hand})
        assert int(after.scopas[0]) == (extra == ",scopa:true")


def test_pictures(house):
    get = lambda path: urllib.request.build_opener(urllib.request.ProxyHandler({})).open(house.server.address + path)
    page = get("/").read().decode()
    pictures = set(re.findall(r"/art/\w+\.webp\?\w+", page))
    faces = json.loads(re.search(r"fromEntries\((\[.*?\])", page)[1])
    assert faces == list(server.AVATARS.values())
    assert len(pictures) >= 4 and not any(p.endswith("?art") for p in pictures)
    pictures |= {f"/art/{name}.webp" for name in ("napoletane", "milanesi")} | {f"/art/avatars/{f}" for f in faces}
    for path in pictures - {"/art/to.webp"}:
        with get(path) as answer:
            assert answer.headers["Content-Type"] == "image/webp" and "immutable" in answer.headers["Cache-Control"]
            assert answer.read(4) == b"RIFF"
    for path in ("/art/../server.py", "/art/", "/art/SOURCES.md"):
        with pytest.raises(urllib.error.HTTPError):
            get(path)
    # The page and the server agree on how many there are.
    names = re.search(r"const REACTIONS=\[(.*?)\]", page)[1]
    assert names.count("','") + 1 == server.REACTIONS
