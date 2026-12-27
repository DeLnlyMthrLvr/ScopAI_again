import jax
import numpy as np
import pytest

from scopai import engine, ppo, think
from scopai.actions import ACTION_CARD

PARAMS = ppo.init_params(jax.random.PRNGKey(3), 32)
# Larger weights: a network with real opinions tells more than a nearly uniform one.
PARAMS = PARAMS | {k: PARAMS[k] * 60 for k in ("card", "takes", "kind")}


@pytest.fixture(scope="module")
def thinker():
    try:
        return think.Thinker(PARAMS)
    except RuntimeError as error:
        pytest.skip(str(error))


@jax.jit
def look(state):
    legal = engine.legal_actions(state)
    return legal, ppo.log_policy(PARAMS, engine.observe(state, engine.current_seat(state)), legal)


step, points = jax.jit(engine.step), jax.jit(engine.points)


def random_deal(seed, moves=40):
    rng = np.random.default_rng(seed)
    start = state = engine.new_deal(jax.random.PRNGKey(seed), seed % 4)
    actions = []
    for _ in range(moves):
        actions.append(int(rng.choice(np.flatnonzero(look(state)[0]))))
        state = step(state, actions[-1])
    return np.asarray(start.where), int(start.leader), actions, state


@pytest.mark.parametrize("seed", range(8))
def test_same_rules_and_network_as_the_engine(thinker, seed):
    hands, leader, actions, state = random_deal(seed)
    replayed = engine.from_hands(hands, leader)
    for t, action in enumerate(actions):
        legal, logits = map(np.asarray, look(replayed))
        moves, chances, _ = thinker.options(hands, leader, think.as_moves(actions[:t]))
        found = {think.as_action(m): c for m, c in zip(moves, chances)}
        assert set(found) == set(np.flatnonzero(legal))
        np.testing.assert_allclose([found[a] for a in sorted(found)], np.exp(logits[legal]), atol=2e-4)
        replayed = step(replayed, action)
    total = np.asarray(points(state).total)
    assert thinker.options(hands, leader, think.as_moves(actions))[2] == total[0] - total[1]


def test_uses_only_what_the_player_knows(thinker):
    hands, leader, actions, state = random_deal(5, 14)
    seat = (leader + 14) % 4
    known = think.known_to(seat, hands, actions)
    played = set(ACTION_CARD[actions])
    assert all((known[c] == hands[c]) if hands[c] == seat or c in played else known[c] == -1 for c in range(40))
    # Swap hidden cards between the other players: exactly the same thought.
    other, hidden = hands.copy(), np.flatnonzero(known < 0)
    other[hidden] = other[hidden][::-1]
    assert (other != hands).any()
    thoughts = [
        thinker.think(think.known_to(seat, h, actions), leader, actions, seed=1, guesses=256, playouts=32)
        for h in (hands, other)
    ]
    assert thoughts[0] == thoughts[1]
    assert look(state)[0][thoughts[0].action]


def test_finds_the_right_card_at_the_end(thinker):
    """Late in a deal there is little to guess, so changes can be checked with many more
    playouts: on average they must be better than the network's favourite."""
    gains = []
    for seed in range(60):
        hands, leader, actions, state = random_deal(100 + seed, 34)
        if look(state)[0].sum() < 2:
            continue
        seat = (leader + 34) % 4
        x = thinker.think(think.known_to(seat, hands, actions), leader, actions, seed, guesses=512, playouts=200)
        if x.action != x.favourite:
            assert x.gain > 0
            known = think.known_to(seat, hands, actions)
            check = thinker.think(known, leader, actions, 999 + seed, guesses=2048, playouts=1500, sure=0)
            gains.append(check.gain if check.action == x.action else 0.0)
    assert len(gains) > 5 and np.mean(gains) > 0.2


def test_table_waits_for_a_thinking_computer(thinker, tmp_path):
    from scopai.models import from_params
    from scopai.table import Seat, Table

    net = from_params(PARAMS, "net")
    table = Table([Seat("me")] + [Seat(f"AI {i}", net, thinker) for i in (1, 2, 3)], 4, None, tmp_path / "m.json")
    changed = 0
    while not table.deal_over:
        if table.thinking is None:
            table.play(0, table.view(0)["options"][0]["action"], len(table.actions))
            continue
        played = len(table.actions)
        mark, ask = table.question()
        thought = ask.func(*ask.args, guesses=128, playouts=24)
        table.answer((0, played + 1), thought)  # an answer to another question changes nothing
        assert len(table.actions) == played
        table.answer(mark, None if played == 20 else thought)
        assert len(table.actions) > played
        changed += played != 20 and thought.action != thought.favourite
    assert changed == len(table.thoughts) > 0
    assert table.review(1, True)["thoughts"] == table.thoughts and "thoughts" not in table.review(1)
    assert '"thinks": true' in (tmp_path / "m.json").read_text()


def test_server_answers_while_the_computer_thinks(thinker, tmp_path, monkeypatch):
    import threading
    import time

    from scopai import server
    from scopai.models import from_params
    from scopai.table import Table

    room = server.Room(server.Shared(["net"], tmp_path, "0042"), "KXRT")
    room.shared.loaded["net", False] = from_params(PARAMS, "net")
    go = threading.Event()
    quick = think.Thinker.think
    monkeypatch.setattr(think.Thinker, "think", lambda *a, **k: go.wait(20) and quick(*a, guesses=128, playouts=24))
    seat = room.join("Anna")
    with pytest.raises(PermissionError):
        room.set_up(seat, {"think": True})
    room.set_dev(seat, True, "0042")
    room.set_up(seat, {"think": True, "target": None})
    room.start()
    room.wake()

    def wait_for(condition):
        until = time.time() + 20
        while not condition():
            assert time.time() < until
            time.sleep(0.02)

    if room.table.thinking is None:
        with room.lock:
            view = room.view(seat)["table"]
            room.table.play(seat, view["options"][0]["action"], len(view["moves"]))
            room.wake()
    began = time.time()
    with room.lock:
        assert room.view(seat)["table"]["thinking"] in (1, 2, 3)
    assert time.time() - began < 2
    go.set()
    while not room.table.deal_over:
        wait_for(lambda: room.table.thinking is None)
        with room.lock:
            if not room.table.deal_over:
                view = room.view(seat)["table"]
                room.table.play(seat, view["options"][0]["action"], len(view["moves"]))
                room.wake()
    assert isinstance(room.table, Table) and room.table.finished[0]["actions"]


def test_thinking_is_the_default(thinker, tmp_path, monkeypatch):
    from scopai import server
    from scopai.models import from_params

    def deal():
        room = server.Room(server.Shared(["net"], tmp_path / "games", "0042"), "KXRT")
        room.shared.loaded["net", False] = from_params(PARAMS, "net")
        room.join("Anna")
        return room

    room = deal()  # nobody has dev mode on
    room.start()
    assert [bool(s.thinker) for s in room.table.seats] == [False, True, True, True]

    def no_compiler(*args):
        raise RuntimeError("no C compiler")

    monkeypatch.setattr(server, "Thinker", no_compiler)
    room = deal()
    room.start()  # plays all the same
    assert not any(s.thinker for s in room.table.seats) and not room.think
    room.set_dev(0, True, "0042")
    with pytest.raises(ValueError):
        room.set_up(0, {"think": True})
