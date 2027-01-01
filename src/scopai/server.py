"""Small web server for playing in the browser. Standard library only.

Everybody opens the same address and writes a name. From there each phone can open
a table of its own, with a new match code, or join a friend's table with its code.
The server gives the phone a secret key for its seat. Nobody is the host: whoever
is at the table can deal. Dev mode needs a second code of 4 digits.
"""
import hashlib
import hmac
import json
import random
import re
import secrets
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import people
from .models import BASELINES, load
from .table import Seat, Table
from .think import Thinker
from .version import version

AWAY_AFTER = 12  # seconds without a request before a person counts as away
ABANDONED_AFTER = 30  # seconds without any of its players before a match gives way to a new one
IDLE_AFTER = 15 * 60  # seconds without a card before a match is over and its table closed
# What the AI players are called, drawn anew for every match.
AI_NAMES = (
    "Adele Agata Aldo Amedeo Beppe Bianca Bruna Carlotta Carmela Cesare Cosimo Dino Donato Elvira Enzo Ettore "
    "Fausto Gina Gino Guido Ida Ines Lia Lino Loredana Luisa Marisa Nando Nello Nives Norma Olga Oreste Ornella "
    "Osvaldo Pina Pino Piero Renzo Rocco Rosa Santo Silvana Tina Tino Tonio Tullio Ugo Vera Wanda"
).split()
LETTERS = "BCDFGHJKMNPQRSTVWXZ"  # for match codes: no vowels, nothing that looks alike
ORDER = (0, 2, 1, 3)  # the second person to join is the partner of the first
LENGTHS = (21, 11, None)
MAX_TABLES = 40
FORGOTTEN_AFTER = 2 * 3600  # seconds without anybody before a table is cleared away
ART = Path(__file__).with_name("art")  # card decks, avatars and reactions
ROBOT = "robot"  # the avatar that only the AI has
REACTIONS = 12  # in reactions.webp
DIOCANE = "diocane"  # one more reaction, which needs dev mode
REACT_FOR = 15  # seconds after a scopa in which people can react
REACT_EVERY = 1.5  # seconds between two reactions of one person
REACTION_LASTS = 6  # seconds in which phones can still fetch a reaction


def _label(spec):
    """"careful", or "main1, update 41000" for a checkpoint file."""
    if spec in BASELINES:
        return f"{spec} (simple rules)"
    path = Path(spec).resolve()
    return f"{path.parent.name}, update {path.stem.lstrip('0') or 0}" if path.suffix == ".pkl" else path.name


def new_code():
    return "".join(secrets.choice(LETTERS) for _ in range(4))


def saved_codes(path):
    """Dev code, and a secret for the passes that phones get, kept in a private file."""
    path, data = Path(path), {"code": f"{secrets.randbelow(10_000):04d}", "secret": secrets.token_hex(16)}
    if path.exists():
        old = json.loads(path.read_text())
        data |= {k: old[k] for k in data if len(str(old.get(k, ""))) == len(data[k])}
    save_codes(path, data)
    return data


def save_codes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o600)
    path.write_text(json.dumps(data))


class Lock:
    """Keeps codes from being guessed by trying: wrong tries make everybody wait."""

    def __init__(self, tries, seconds=60):
        self.tries, self.seconds = tries, seconds
        self.wrong, self.until = 0, 0.0

    def check(self, right, problem="wrong code"):
        wait = self.until - time.monotonic()
        if wait > 0:
            raise ValueError(f"too many wrong codes, wait {int(wait) + 1} seconds")
        if not right:
            self.wrong += 1
            if self.wrong >= self.tries:
                self.wrong, self.until = 0, time.monotonic() + self.seconds
            raise ValueError(problem)
        self.wrong = 0


class Closed(PermissionError):
    """The table of this phone was closed. The text says why."""


class Person:
    def __init__(self, name, phone=""):
        self.phone = phone  # a random mark the phone gave itself, to know it again
        self.visit = None  # another one, new each time the game is opened
        self.name, self.key, self.seen = name, secrets.token_urlsafe(16), time.monotonic()
        self.unlocked = self.dev = False  # knows the dev code, has dev mode on
        self.avatar = None  # name of a picture, without one the first letter of the name
        self.reaction = None  # the last one: its number, what it was, and when

    @property
    def here(self):
        return time.monotonic() - self.seen < AWAY_AFTER


def _clean(name):
    name = " ".join(str(name or "").split())[:14]
    if not name:
        raise ValueError("write your name first")
    return name


def avatars():
    """Files by name: every picture in art/avatars is one. The number in front gives the order."""
    files = sorted(f.name for f in (ART / "avatars").iterdir() if re.fullmatch(r"[\w-]+\.(webp|png)", f.name, re.ASCII))
    return {re.sub(r"^\d+-|\.\w+$", "", name): name for name in files}


AVATARS = avatars()


def _avatar(name):
    """Somebody can keep a name whose picture is gone by now, and gets the letter again."""
    return name if isinstance(name, str) and name in AVATARS and name != ROBOT else None


class Shared:
    """What all tables use together: the models on offer, the dev code and the log."""

    def __init__(self, specs=(), games=Path("runs/games"), code="0000"):
        self.specs = [str(s) for s in specs] + list(BASELINES)  # only these can be loaded
        self.games = Path(games) if games else None
        self.log_file = self.games.parent / "game.log" if self.games else None
        self.code, self.dev_lock, self.unlocked = code, Lock(5), set()  # visits that gave the dev code
        self.address = None  # where other people reach the game, if known
        self.lock, self.loaded, self.thinkers = threading.RLock(), {}, {}
        self.one_at_a_time = threading.Lock()  # one thought uses all processors already

    def model(self, spec, best_move=False):
        if spec not in self.specs:
            raise ValueError("unknown player")
        with self.lock:
            if (spec, best_move) not in self.loaded:
                self.loaded[spec, best_move] = load(spec, best_move)
            return self.loaded[spec, best_move]

    def thinker(self, spec):
        with self.lock:
            if spec not in self.thinkers:
                model = self.model(spec)
                weights = people.load(self.games.parent / "people.json") if self.games else people.WEIGHTS
                self.thinkers[spec] = Thinker(model.params, weights) if model.is_network else None
            return self.thinkers[spec]

    def log(self, *words):
        """What happened when, for finding connection problems. No codes, keys or cards."""
        if not self.log_file:
            return
        with self.lock:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            if self.log_file.exists() and self.log_file.stat().st_size > 1_000_000:
                self.log_file.replace(self.log_file.with_suffix(".old.log"))
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(" ".join([time.strftime("%H:%M:%S"), *(" ".join(str(w).split()) for w in words)]) + "\n")


class Room:
    """One table and the people who joined it."""

    def __init__(self, shared, code, number=1):
        self.shared, self.code, self.number = shared, code, number
        self.specs = shared.specs
        self.table, self.match = None, 0
        self.people = [None] * 4  # who has joined; the AI plays the empty seats
        self.players = [None] * 4  # who plays the current match
        self.models = [self.specs[0]] * 4
        self.target, self.best_move = 21, False
        self.think = True  # computers think before they play; dev mode can turn it off
        self.played, self.played_at = None, 0.0  # the last card, and when it came
        self.scope, self.scopa_at = None, float("-inf")  # scopas so far, and when the last one came
        self.reacted = 0  # how many reactions there were
        self.lock = threading.RLock()

    def seat_of(self, key):
        for seat, p in enumerate(self.people):
            if p and secrets.compare_digest(p.key.encode(), str(key or "").encode()):
                return seat
        raise PermissionError("join the table first")

    def _thinker(self, spec):
        """None where thinking is off or this computer cannot do it: then the network plays alone."""
        if not self.think:
            return None
        try:
            return self.shared.thinker(spec)
        except RuntimeError as error:
            self.log(f"playing without thinking: {error}")
            self.think = False
            return None

    def _let_think(self, table):
        """Runs beside the server, so that phones get their answers meanwhile."""
        while True:
            with self.lock:
                if self.table is not table or table.thinking is None:
                    table.busy = False
                    return
                mark, ask = table.question()
            try:
                with self.shared.one_at_a_time:
                    thought = ask()
            except Exception as error:
                traceback.print_exc()
                self.log(f"thinking failed: {type(error).__name__}: {error}")
                thought = None
            with self.lock:
                if self.table is table:
                    table.answer(mark, thought)
                    self._watch_scopas()

    def wake(self):
        """Call after every change of the table."""
        table = self.table
        self._watch_scopas()
        if table and table.thinking is not None and not getattr(table, "busy", False):
            table.busy = True
            threading.Thread(target=self._let_think, args=(table,), daemon=True).start()

    def _watch_scopas(self):
        if self.table:
            scope = (self.match, len(self.table.finished), sum(m["scopa"] for m in self.table.moves))
            if scope != self.scope and scope[2]:
                self.scopa_at = time.monotonic()
            self.scope = scope

    def log(self, *words):
        self.shared.log(f"table {self.number}:", *words)

    @property
    def last_seen(self):
        return max((p.seen for p in self.people if p), default=float("-inf"))

    @property
    def playing(self):
        if self.table is None or self.table.winner is not None:
            return False
        last = max((p.seen for p, q in zip(self.people, self.players) if p and p is q), default=float("-inf"))
        return time.monotonic() - last < ABANDONED_AFTER

    @property
    def quiet(self):
        """Seconds since the last card or deal of a match that is not over yet, else 0."""
        table = self.table
        if table is None or table.winner is not None:
            return 0
        now, played = time.monotonic(), (self.match, len(table.finished), len(table.actions))
        if played != self.played:
            self.played, self.played_at = played, now
        return now - self.played_at

    def close(self):
        """Finish the match as it stands. Returns what to tell the phone with each key."""
        table, self.table = self.table, None
        table.stop("nobody played")
        self.log(f"closed, nobody played for {IDLE_AFTER // 60} minutes, score {table.score[0]}:{table.score[1]}")
        told = {}
        for seat, p in enumerate(self.people):
            if p:
                text = f"nobody played for {IDLE_AFTER // 60} minutes, so the match is over and the table closed"
                if table.finished and self.players[seat] is p:
                    text += f". Final score: you {table.score[seat % 2]}, they {table.score[1 - seat % 2]}"
                told[p.key] = text
        return told

    def _not_playing(self):
        if self.playing:
            raise ValueError("a match is being played")

    # --- what people do -----------------------------------------------------

    def join(self, name, seat=None, phone=""):
        """Take a seat, and get its key. The same name gets its own seat back once
        the phone that had it is away, for example after closing the page."""
        name, phone = _clean(name), str(phone or "")[:40]
        for i, p in enumerate(self.people):
            if p and p.name.casefold() == name.casefold():
                same = bool(phone) and phone == p.phone
                if same and p.here:
                    return i  # two pages in one browser share the seat, and its key
                if p.here:
                    raise ValueError(f"{p.name} is already at the table. If that is you, close the other page and try again in {AWAY_AFTER} seconds")
                p.phone = phone
                p.key, p.seen = secrets.token_urlsafe(16), time.monotonic()  # the old phone is out
                p.unlocked, p.dev, p.visit = False, False, None
                return i
        free = [i for i in ORDER if self.people[i] is None]
        if not free:
            raise ValueError("the table is full")
        seat = seat if seat in free else free[0]
        self.people[seat] = Person(name, phone)
        return seat

    def set_name(self, seat, name):
        name = _clean(name)
        if any(p and i != seat and p.name.casefold() == name.casefold() for i, p in enumerate(self.people)):
            raise ValueError("somebody else has that name")
        self.people[seat].name = name

    def set_avatar(self, seat, name):
        self.people[seat].avatar = _avatar(name)

    def react(self, seat, what):
        """Show the others a face. Only when it cannot help a partner: for a moment
        after a scopa, and once the deal is over."""
        table, me, now = self.at_table(seat), self.people[seat], time.monotonic()
        if what == DIOCANE:
            if not me.dev:
                raise PermissionError("turn on dev mode first")
        elif type(what) is not int or what not in range(REACTIONS):
            raise ValueError("unknown reaction")
        if not table.deal_over and now - self.scopa_at > REACT_FOR:
            raise ValueError("reactions are for after a scopa or a deal")
        if me.reaction and now - me.reaction[2] < REACT_EVERY:
            raise ValueError("one at a time")
        self.reacted += 1
        me.reaction = (self.reacted, what, now)

    def sit(self, seat, to):
        """Move to a seat that the AI has."""
        self._not_playing()
        if to not in range(4) or self.people[to]:
            raise ValueError("that seat is taken")
        self.people[to], self.people[seat] = self.people[seat], None

    def leave(self, seat):
        self._not_playing()
        self.people[seat] = None

    def free(self, seat):
        """Give the seat of somebody who is away to the AI."""
        self._not_playing()
        if seat not in range(4) or not self.people[seat]:
            raise ValueError("nobody has that seat")
        if self.people[seat].here:
            raise ValueError(f"{self.people[seat].name} is here")
        self.people[seat] = None

    def visited(self, seat, visit):
        """Somebody who opened the game anew has to give the dev code again."""
        p, visit = self.people[seat], str(visit or "")[:40]
        if visit != p.visit:
            p.visit, p.unlocked = visit, visit in self.shared.unlocked
            p.dev = p.dev and p.unlocked

    def set_dev(self, seat, on, code=None):
        """Dev mode for one person, who gives the code once per visit."""
        p = self.people[seat]
        if on and not p.unlocked:
            self.shared.dev_lock.check(secrets.compare_digest(str(code or "").encode(), self.shared.code.encode()))
            p.unlocked = True
            if len(p.visit or "") >= 16:  # not again at the next table of the same visit
                self.shared.unlocked.add(p.visit)
        p.dev = on

    def set_up(self, seat, data):
        """Change the match before it starts. Models only in dev mode."""
        if "target" in data:
            if data["target"] not in LENGTHS:
                raise ValueError("unknown match length")
            self.target = data["target"]
        if "models" in data or "best_move" in data or "think" in data:
            if not self.people[seat].dev:
                raise PermissionError("turn on dev mode first")
            if "models" in data:
                if len(data["models"]) != 4 or any(m not in self.specs for m in data["models"]):
                    raise ValueError("unknown player")
                self.models = list(data["models"])
            self.best_move = bool(data.get("best_move", self.best_move))
            if data.get("think"):
                try:
                    self.shared.thinker(self.specs[0])  # compiles on first use, so problems show up here
                except RuntimeError as error:
                    raise ValueError(f"the AI cannot think on this computer: {error}") from None
            self.think = bool(data.get("think", self.think))

    def start(self):
        self._not_playing()
        # Without dev mode the first model plays, as in training.
        dev = any(p and p.dev for p in self.people)
        taken = {word for p in self.people if p for word in p.name.casefold().split()}
        names = random.sample([name for name in AI_NAMES if name.casefold() not in taken], 4)
        chosen = []
        for i, p in enumerate(self.people):
            if p:
                chosen.append(Seat(p.name))
            else:
                spec = self.models[i] if dev else self.specs[0]
                thinker = self._thinker(spec)
                chosen.append(Seat(names[i], self.shared.model(spec, dev and self.best_move), thinker))
        save_to = None
        if self.shared.games:
            save_to = self.shared.games / f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}.json"
        advisor = None if self.specs[0] in BASELINES else self.shared.model(self.specs[0])
        self.table = Table(chosen, secrets.randbits(31), self.target, save_to, advisor)
        self.players = list(self.people)
        self.match += 1

    def end(self, seat):
        self.at_table(seat)
        self.table = None

    def _plays(self, seat):
        return self.table is not None and self.players[seat] is self.people[seat]

    def at_table(self, seat):
        if not self._plays(seat):
            raise ValueError("you are not in this match")
        return self.table

    def view(self, seat):
        me = self.people[seat]
        me.seen = time.monotonic()
        data = {
            "you": seat,
            "match": self.match,
            "code": self.code,
            "address": self.shared.address,
            "people": [bool(p) for p in self.people],
            "names": [p.name if p else "AI" for p in self.people],
            "here": [bool(p) and p.here for p in self.people],
            "avatars": [p.avatar if p else None for p in self.people],
            "target": self.target,
            "dev": me.dev,
            "unlocked": me.unlocked,
            "playing": self.playing,
            "closing": self.quiet > IDLE_AFTER - 60,
            "table": None,
        }
        if me.dev:
            data |= {
                "version": version() or "unknown version",
                "players": [{"id": s, "label": _label(s)} for s in self.specs],
                "models": self.models,
                "best_move": self.best_move,
                "think": self.think,
            }
        if self._plays(seat):
            now = time.monotonic()
            data["reactions"] = [
                p.reaction[:2] if p and p.reaction and now - p.reaction[2] < REACTION_LASTS else None for p in self.people
            ]
            data["table"] = self.table.view(seat) | {"chances": self.table.advice(seat), "thinking": self.table.thinking}
            if me.dev:
                data["table"]["aids"] = self.table.aids(seat)
                data["table"]["models"] = [
                    s.model.name + (", thinks" if s.thinker else "") if s.model else None for s in self.table.seats
                ]
        return data


class House:
    """All tables. Each has its own code, people and match."""

    def __init__(self, specs=(), games=Path("runs/games"), code="0000", secret=None):
        self.shared = Shared(specs, games, code)
        self.secret = secret or secrets.token_hex(16)
        self.rooms, self.count = {}, 0
        self.closed = {}  # keys of phones whose table was closed, and what to tell them
        self.lock, self.join_lock = threading.RLock(), Lock(8)

    def ticket(self, code):
        """Proof that a phone sat at the table with this code. After a restart of the
        game it opens the table again."""
        return hmac.new(self.secret.encode(), code.encode(), hashlib.sha256).hexdigest()[:32]

    def _open(self, code=None):
        now = time.monotonic()
        idle = sorted((r.last_seen, r.code) for r in self.rooms.values() if now - r.last_seen > AWAY_AFTER)
        for i, (seen, old) in enumerate(idle):
            if now - seen > FORGOTTEN_AFTER or len(self.rooms) >= MAX_TABLES:
                del self.rooms[old]
        if len(self.rooms) >= MAX_TABLES:
            raise ValueError("there are too many tables, join one of them")
        while code is None or code in self.rooms:
            code = new_code()
        self.count += 1
        self.rooms[code] = Room(self.shared, code, self.count)
        return self.rooms[code]

    def _sit(self, room, name, seat, phone, avatar):
        with room.lock:
            seat = room.join(name, seat, phone)
            person = room.people[seat]
            person.avatar = _avatar(avatar)
            room.log(person.name, "joined, seat", seat)
            answer = room.view(seat) | {"key": person.key, "ticket": self.ticket(room.code)}
        for other in list(self.rooms.values()):  # nobody sits at two tables
            if other is not room and phone:
                with other.lock:
                    for i, p in enumerate(other.people):
                        if p and p.phone == phone and (not other.playing or other.people.count(None) == 3):
                            other.people[i] = None
                self._clear(other)
        return answer

    def close_idle(self):
        """Close the tables where nobody has played for too long."""
        for room in list(self.rooms.values()):
            if room.quiet < IDLE_AFTER:
                continue
            with self.lock, room.lock:
                if room.quiet >= IDLE_AFTER and self.rooms.pop(room.code, None):
                    self.closed |= room.close()
                    self.closed = dict(list(self.closed.items())[-4 * MAX_TABLES :])

    def _clear(self, room):
        if not any(room.people):
            self.rooms.pop(room.code, None)

    def new(self, name, phone="", avatar=None):
        """Open a table. Whoever does so gets the first seat."""
        _clean(name)
        with self.lock:
            return self._sit(self._open(), name, 0, str(phone or "")[:40], avatar)

    def join(self, code, name, seat=None, phone="", ticket=None, avatar=None):
        code = str(code or "").strip().upper()
        with self.lock:
            sat_here = len(code) == 4 and hmac.compare_digest(str(ticket or "").encode(), self.ticket(code).encode())
            if not sat_here:
                self.join_lock.check(code in self.rooms, "there is no table with this code")
            _clean(name)
            return self._sit(self.rooms.get(code) or self._open(code), name, seat, str(phone or "")[:40], avatar)

    def find(self, key):
        """The table where this key has a seat."""
        for room in list(self.rooms.values()):
            for p in room.people:
                if p and secrets.compare_digest(p.key.encode(), str(key or "").encode()):
                    return room
        if str(key) in self.closed:
            raise Closed(self.closed[key])
        raise PermissionError("join a table first")

    def leave(self, room, seat):
        with self.lock, room.lock:
            room.leave(seat)
            self._clear(room)


def _handler(house):
    art = {f"/art/{f.name}": f.read_bytes() for f in sorted(ART.glob("*.webp"))}
    art |= {f"/art/avatars/{name}": (ART / "avatars" / name).read_bytes() for name in AVATARS.values()}
    # Phones keep the pictures for good. New ones get a new address through this mark.
    mark = hashlib.sha256(b"".join(art.values())).hexdigest()[:10].encode()
    page = Path(__file__).with_name("game.html").read_bytes().replace(b"?art", b"?" + mark)
    page = page.replace(b'"avatar files"', json.dumps(list(AVATARS.values())).encode())
    icon = Path(__file__).with_name("icon.png").read_bytes()

    def answer(path, data):
        """Every request holds the key of the seat in its body, so that no tunnel
        or browser can lose it on the way."""
        if path == "/api/new":
            return house.new(data.get("name"), data.get("phone"), data.get("avatar"))
        if path == "/api/join":
            return house.join(*(data.get(k) for k in ("code", "name", "seat", "phone", "ticket", "avatar")))
        room = house.find(data.get("key"))
        if path == "/api/leave":
            house.leave(room, room.seat_of(data.get("key")))
            return {}
        with room.lock:
            return at_table(room, path, data)

    def at_table(room, path, data):
        seat = room.seat_of(data.get("key"))
        me = room.people[seat]
        room.visited(seat, data.get("visit"))
        gap = time.monotonic() - me.seen
        if gap > 6:
            room.log(me.name, f"silent for {gap:.0f} s")
        for text in list(data.get("notes") or [])[:8]:
            room.log(me.name, "reports:", str(text)[:200])
        if path == "/api/review":
            return room.at_table(seat).review(int(data["deal"]), me.dev)
        if path == "/api/play":
            room.at_table(seat).play(seat, int(data["action"]), int(data["t"]), bool(data.get("advised")))
        elif path == "/api/next":
            room.at_table(seat).next_deal(seat)
        elif path == "/api/flag":
            room.at_table(seat).flag(seat, int(data["deal"]), int(data["move"]), data.get("note", ""))
        elif path == "/api/name":
            room.set_name(seat, data["name"])
        elif path == "/api/avatar":
            room.set_avatar(seat, data["avatar"])
        elif path == "/api/react":
            room.react(seat, data["what"])
        elif path == "/api/sit":
            room.sit(seat, data["seat"])
        elif path == "/api/free":
            room.free(data["seat"])
        elif path == "/api/dev":
            room.set_dev(seat, bool(data["on"]), data.get("code"))
        elif path == "/api/setup":
            room.set_up(seat, data)
        elif path == "/api/start":
            room.start()
            room.log("new match, dealt by", me.name)
        elif path == "/api/end":
            room.end(seat)
        elif path != "/api/state":
            raise ValueError("unknown request")
        room.wake()
        return room.view(room.seat_of(data["key"]))

    class Handler(BaseHTTPRequestHandler):
        timeout = 60  # drops connections that stay silent
        protocol_version = "HTTP/1.1"  # one connection for many requests, easier on a tunnel
        disable_nagle_algorithm = True
        wbufsize = -1  # head and body leave together

        def log_message(self, *args):
            pass

        def _send(self, status, body, kind="application/json; charset=utf-8", cache="no-store"):
            body = body if isinstance(body, bytes) else body.encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/icon.png":
                return self._send(200, icon, "image/png", "max-age=86400")
            if path in art:
                return self._send(200, art[path], f"image/{path[-4:].strip('.')}", "public, max-age=31536000, immutable")
            if path == "/" or path.startswith("/s/"):  # /s/ was used by older links
                return self._send(200, page, "text/html; charset=utf-8")
            self._send(404, "{}")

        def do_POST(self):
            size = self.headers.get("Content-Length") or "0"
            size = int(size) if size.isdigit() else 10**9
            if size > 10_000:
                self.close_connection = True  # the body stays unread
                return self._send(413, "{}")
            raw, began = self.rfile.read(size), time.monotonic()
            try:
                data = json.loads(raw or b"{}")
                if not isinstance(data, dict):
                    raise ValueError("unknown request")
                body = json.dumps(answer(urlsplit(self.path).path, data))
                if time.monotonic() - began > 3:
                    house.shared.log(f"slow answer: {self.path} took {time.monotonic() - began:.0f} s")
                self._send(200, body)
            except Closed as error:
                self._send(410, json.dumps({"error": str(error)}))
            except PermissionError as error:
                self._send(403, json.dumps({"error": str(error)}))
            except (ValueError, KeyError, TypeError) as error:
                self._send(400, json.dumps({"error": str(error)}))
            except Exception as error:  # a broken checkpoint, for example
                traceback.print_exc()
                house.shared.log(f"error in {self.path}: {type(error).__name__}: {error}")
                self._send(500, json.dumps({"error": f"{type(error).__name__}: {error}"}))

    return Handler


def _watch(house):
    """Runs beside the server, because phones that are away ask for nothing."""
    while True:
        time.sleep(15)
        try:
            house.close_idle()
        except Exception:
            traceback.print_exc()


def serve(house, host="127.0.0.1", port=8421, address=None, url=None):
    """Create the server. `address` is this computer on the local network. `url` is
    where others reach the game when that is somewhere else, such as a tunnel."""
    server = ThreadingHTTPServer((host, port), _handler(house))
    server.daemon_threads = True
    threading.Thread(target=_watch, args=(house,), daemon=True).start()
    server.address = f"http://{address or host}:{server.server_address[1]}"
    house.shared.address = url.rstrip("/") if url else server.address if address else None
    return server
