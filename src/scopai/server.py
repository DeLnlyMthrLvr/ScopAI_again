"""Small web server for playing in the browser. Standard library only.

Everybody opens the same address and joins with a name and the match code. The
server then gives that phone a secret key for its seat. Nobody is the host:
whoever is at the table can deal. Dev mode needs a second code of 4 digits.
"""
import json
import secrets
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .models import BASELINES, load
from .table import Seat, Table

AWAY_AFTER = 12  # seconds without a request before a person counts as away
ABANDONED_AFTER = 30  # seconds without any of its players before a match gives way to a new one
LETTERS = "BCDFGHJKMNPQRSTVWXZ"  # for match codes: no vowels, nothing that looks alike
ORDER = (0, 2, 1, 3)  # the second person to join is the partner of the first
LENGTHS = (21, 11, None)


def _label(spec):
    """"careful", or "main1, update 41000" for a checkpoint file."""
    if spec in BASELINES:
        return f"{spec} (simple rules)"
    path = Path(spec).resolve()
    return f"{path.parent.name}, update {path.stem.lstrip('0') or 0}" if path.suffix == ".pkl" else path.name


def new_codes():
    return {"match": "".join(secrets.choice(LETTERS) for _ in range(4)), "code": f"{secrets.randbelow(10_000):04d}"}


def saved_codes(path, renew_match=False):
    """Match code and dev code that stay the same between games, kept in a private file."""
    path, data = Path(path), new_codes()
    if path.exists():
        old = json.loads(path.read_text())
        if len(str(old.get("code", ""))) == 4:
            data["code"] = old["code"]
        if len(str(old.get("match", ""))) == 4 and not renew_match:
            data["match"] = old["match"]
    save_codes(path, data)
    return data


def save_codes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o600)
    path.write_text(json.dumps(data))


class Lock:
    """A code that cannot be guessed by trying: wrong tries make everybody wait."""

    def __init__(self, code, tries, seconds=60):
        self.code, self.tries, self.seconds = code, tries, seconds
        self.wrong, self.until = 0, 0.0

    def check(self, code):
        wait = self.until - time.monotonic()
        if wait > 0:
            raise ValueError(f"too many wrong codes, wait {int(wait) + 1} seconds")
        if not secrets.compare_digest(str(code or "").strip().upper().encode(), self.code.encode()):
            self.wrong += 1
            if self.wrong >= self.tries:
                self.wrong, self.until = 0, time.monotonic() + self.seconds
            raise ValueError("wrong code")
        self.wrong = 0


class Person:
    def __init__(self, name, phone=""):
        self.phone = phone  # a random mark the phone gave itself, to know it again
        self.name, self.key, self.seen = name, secrets.token_urlsafe(16), time.monotonic()
        self.unlocked = self.dev = False  # knows the dev code, has dev mode on

    @property
    def here(self):
        return time.monotonic() - self.seen < AWAY_AFTER


def _clean(name):
    name = " ".join(str(name or "").split())[:14]
    if not name:
        raise ValueError("write your name first")
    return name


class Room:
    """One table, the people who joined and the models on offer."""

    def __init__(self, specs=(), games=Path("runs/games"), match=None, code=None):
        self.specs = [str(s) for s in specs] + list(BASELINES)  # only these can be loaded
        self.games = Path(games) if games else None
        fresh = new_codes()
        self.match_lock, self.dev_lock = Lock(match or fresh["match"], 8), Lock(code or fresh["code"], 5)
        self.address = None  # where other people reach the game, if known
        self.table, self.match = None, 0
        self.people = [None] * 4  # who has joined; the AI plays the empty seats
        self.players = [None] * 4  # who plays the current match
        self.models = [self.specs[0]] * 4
        self.target, self.best_move = 21, False
        self.lock = threading.RLock()
        self.log_file = self.games.parent / "game.log" if self.games else None
        self.loaded = {}

    def seat_of(self, key):
        for seat, p in enumerate(self.people):
            if p and secrets.compare_digest(p.key.encode(), str(key or "").encode()):
                return seat
        raise PermissionError("join the table first")

    def model(self, spec, best_move=False):
        if spec not in self.specs:
            raise ValueError("unknown player")
        if (spec, best_move) not in self.loaded:
            self.loaded[spec, best_move] = load(spec, best_move)
        return self.loaded[spec, best_move]

    def log(self, *words):
        """What happened when, for finding connection problems. No codes, keys or cards."""
        if self.log_file:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            if self.log_file.exists() and self.log_file.stat().st_size > 1_000_000:
                self.log_file.replace(self.log_file.with_suffix(".old.log"))
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(" ".join([time.strftime("%H:%M:%S"), *(" ".join(str(w).split()) for w in words)]) + "\n")

    @property
    def playing(self):
        if self.table is None or self.table.winner is not None:
            return False
        last = max((p.seen for p, q in zip(self.people, self.players) if p and p is q), default=float("-inf"))
        return time.monotonic() - last < ABANDONED_AFTER

    def _not_playing(self):
        if self.playing:
            raise ValueError("a match is being played")

    # --- what people do -----------------------------------------------------

    def join(self, code, name, seat=None, phone=""):
        """Take a seat, and get its key. The same name gets its own seat back once
        the phone that had it is away, for example after closing the page."""
        self.match_lock.check(code)
        name, phone = _clean(name), str(phone or "")[:40]
        for i, p in enumerate(self.people):
            if p and p.name.casefold() == name.casefold():
                if p.here and not (phone and p.phone and secrets.compare_digest(phone.encode(), p.phone.encode())):
                    raise ValueError(f"{p.name} is already at the table. If that is you, close the other page and try again in {AWAY_AFTER} seconds")
                p.phone = phone
                p.key, p.seen = secrets.token_urlsafe(16), time.monotonic()  # the old phone is out
                p.unlocked = p.dev = False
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

    def set_dev(self, seat, on, code=None):
        """Dev mode for one person, who gives the code once."""
        p = self.people[seat]
        if on and not p.unlocked:
            self.dev_lock.check(code)
            p.unlocked = True
        p.dev = on

    def set_up(self, seat, data):
        """Change the match before it starts. Models only in dev mode."""
        if "target" in data:
            if data["target"] not in LENGTHS:
                raise ValueError("unknown match length")
            self.target = data["target"]
        if "models" in data or "best_move" in data:
            if not self.people[seat].dev:
                raise PermissionError("turn on dev mode first")
            if "models" in data:
                if len(data["models"]) != 4 or any(m not in self.specs for m in data["models"]):
                    raise ValueError("unknown player")
                self.models = list(data["models"])
            self.best_move = bool(data.get("best_move", self.best_move))

    def start(self):
        self._not_playing()
        # Without dev mode the first model plays, as in training.
        dev = any(p and p.dev for p in self.people)
        chosen, computers = [], self.people.count(None)
        for i, p in enumerate(self.people):
            if p:
                chosen.append(Seat(p.name))
            else:
                number = 1 + self.people[:i].count(None)
                model = self.model(self.models[i] if dev else self.specs[0], dev and self.best_move)
                chosen.append(Seat(f"AI {number}" if computers > 1 else "AI", model))
        save_to = None
        if self.games:
            save_to = self.games / f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}.json"
        advisor = None if self.specs[0] in BASELINES else self.model(self.specs[0])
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
            "code": self.match_lock.code,
            "address": self.address,
            "people": [bool(p) for p in self.people],
            "names": [p.name if p else "AI" for p in self.people],
            "here": [bool(p) and p.here for p in self.people],
            "target": self.target,
            "dev": me.dev,
            "unlocked": me.unlocked,
            "playing": self.playing,
            "table": None,
        }
        if me.dev:
            data |= {
                "players": [{"id": s, "label": _label(s)} for s in self.specs],
                "models": self.models,
                "best_move": self.best_move,
            }
        if self._plays(seat):
            data["table"] = self.table.view(seat) | {"chances": self.table.advice(seat)}
            if me.dev:
                data["table"]["aids"] = self.table.aids(seat)
                data["table"]["models"] = [s.model.name if s.model else None for s in self.table.seats]
        return data


def _handler(room):
    page = Path(__file__).with_name("game.html").read_bytes()
    icon = Path(__file__).with_name("icon.png").read_bytes()

    def answer(path, data):
        """Every request holds the key of the seat in its body, so that no tunnel
        or browser can lose it on the way."""
        if path == "/api/join":
            seat = room.join(data.get("code"), data.get("name"), data.get("seat"), data.get("phone"))
            room.log(room.people[seat].name, "joined, seat", seat)
            return room.view(seat) | {"key": room.people[seat].key}
        seat = room.seat_of(data.get("key"))
        me = room.people[seat]
        gap = time.monotonic() - me.seen
        if gap > 6:
            room.log(me.name, f"silent for {gap:.0f} s")
        for text in list(data.get("notes") or [])[:8]:
            room.log(me.name, "reports:", str(text)[:200])
        if path == "/api/review":
            return room.at_table(seat).review(int(data["deal"]), me.dev)
        if path == "/api/play":
            room.at_table(seat).play(seat, int(data["action"]), int(data["t"]))
        elif path == "/api/next":
            room.at_table(seat).next_deal(seat)
        elif path == "/api/flag":
            room.at_table(seat).flag(seat, int(data["deal"]), int(data["move"]), data.get("note", ""))
        elif path == "/api/name":
            room.set_name(seat, data["name"])
        elif path == "/api/sit":
            room.sit(seat, data["seat"])
        elif path == "/api/free":
            room.free(data["seat"])
        elif path == "/api/leave":
            room.leave(seat)
            return {}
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
                with room.lock:
                    body = json.dumps(answer(urlsplit(self.path).path, data))
                if time.monotonic() - began > 3:
                    room.log(f"slow answer: {self.path} took {time.monotonic() - began:.0f} s")
                self._send(200, body)
            except PermissionError as error:
                self._send(403, json.dumps({"error": str(error)}))
            except (ValueError, KeyError, TypeError) as error:
                self._send(400, json.dumps({"error": str(error)}))
            except Exception as error:  # a broken checkpoint, for example
                traceback.print_exc()
                room.log(f"error in {self.path}: {type(error).__name__}: {error}")
                self._send(500, json.dumps({"error": f"{type(error).__name__}: {error}"}))

    return Handler


def serve(room, host="127.0.0.1", port=8421, address=None, url=None):
    """Create the server. `address` is this computer on the local network. `url` is
    where others reach the game when that is somewhere else, such as a tunnel."""
    server = ThreadingHTTPServer((host, port), _handler(room))
    server.daemon_threads = True
    server.address = f"http://{address or host}:{server.server_address[1]}"
    room.address = url.rstrip("/") if url else server.address if address else None
    return server
