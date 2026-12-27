"""Small web server for playing in the browser. Standard library only.

Each seat has its own secret key, part of that person's link. A key opens only
that seat, and only the first one (the host) can set up the table. Dev mode needs
a 4-digit code as well.
"""
import json
import secrets
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .models import BASELINES, load
from .table import Seat, Table

HOST_SEAT = 0
AWAY_AFTER = 12  # seconds without a request before a person counts as away
TRIES, LOCK_SECONDS = 5, 60  # wrong dev codes before everybody has to wait
LENGTHS = (21, 11, None)


def _label(spec):
    """"careful", or "main1, update 41000" for a checkpoint file."""
    if spec in BASELINES:
        return f"{spec} (simple rules)"
    path = Path(spec).resolve()
    return f"{path.parent.name}, update {path.stem.lstrip('0') or 0}" if path.suffix == ".pkl" else path.name


def new_secrets():
    return {"keys": [secrets.token_urlsafe(12) for _ in range(4)], "code": f"{secrets.randbelow(10_000):04d}"}


def saved_secrets(path, renew=False):
    """Links and dev code that stay the same between games, kept in a private file."""
    path = Path(path)
    if path.exists() and not renew:
        data = json.loads(path.read_text())
        if len(data.get("keys", [])) == 4 and len(str(data.get("code", ""))) == 4:
            return data
    data = new_secrets()
    save_secrets(path, data)
    return data


def save_secrets(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o600)
    path.write_text(json.dumps(data))


class Room:
    """One table, the people allowed in and the models on offer."""

    def __init__(self, specs=(), games=Path("runs/games"), keys=None, code=None):
        self.specs = [str(s) for s in specs] + list(BASELINES)  # only these can be loaded
        self.games = Path(games) if games else None
        fresh = new_secrets()
        self.keys, self.code = keys or fresh["keys"], code or fresh["code"]
        self.links = []  # filled by serve()
        self.address = None  # where other people reach the game, if known
        self.table, self.match = None, 0
        self.people = [True, False, False, False]  # which seats the host keeps for people
        self.names = ["", "", "", ""]
        self.models = [self.specs[0]] * 4
        self.target, self.best_move = 21, False
        self.seen = [0.0] * 4  # when each seat last asked for the state
        self.unlocked, self.dev = set(), set()  # seats that know the code, seats with dev mode on
        self.wrong, self.locked_until = 0, 0.0
        self.lock = threading.RLock()
        self.loaded = {}

    def seat_of(self, key):
        for seat, k in enumerate(self.keys):
            if secrets.compare_digest(k.encode(), str(key or "").encode()):
                return seat
        raise PermissionError("this link is not valid")

    def model(self, spec, best_move=False):
        if spec not in self.specs:
            raise ValueError("unknown player")
        if (spec, best_move) not in self.loaded:
            self.loaded[spec, best_move] = load(spec, best_move)
        return self.loaded[spec, best_move]

    def name(self, seat):
        return self.names[seat] or f"Player {seat + 1}"

    # --- what people do -----------------------------------------------------

    def set_name(self, seat, name):
        self.names[seat] = " ".join(str(name).split())[:14]

    def set_dev(self, seat, on, code=None):
        """Dev mode for one person. The code is asked once; wrong ones cost time,
        since four digits could otherwise be guessed."""
        if on and seat not in self.unlocked:
            wait = self.locked_until - time.monotonic()
            if wait > 0:
                raise ValueError(f"too many wrong codes, wait {int(wait) + 1} seconds")
            if not secrets.compare_digest(str(code or "").encode(), self.code.encode()):
                self.wrong += 1
                if self.wrong >= TRIES:
                    self.wrong, self.locked_until = 0, time.monotonic() + LOCK_SECONDS
                raise ValueError("wrong code")
            self.wrong = 0
            self.unlocked.add(seat)
        (self.dev.add if on else self.dev.discard)(seat)

    def set_up(self, seat, data):
        """The host changes the table before a match. Models only in dev mode."""
        self._host(seat)
        if "people" in data:
            people = [bool(p) for p in data["people"]]
            if len(people) != 4 or not people[HOST_SEAT]:
                raise ValueError("the host keeps the first seat")
            self.people = people
        if "target" in data:
            if data["target"] not in LENGTHS:
                raise ValueError("unknown match length")
            self.target = data["target"]
        if "models" in data or "best_move" in data:
            if seat not in self.dev:
                raise PermissionError("turn on dev mode first")
            if "models" in data:
                if len(data["models"]) != 4 or any(m not in self.specs for m in data["models"]):
                    raise ValueError("unknown player")
                self.models = list(data["models"])
            self.best_move = bool(data.get("best_move", self.best_move))

    def _host(self, seat):
        if seat != HOST_SEAT:
            raise PermissionError("only the host can do that")

    def start(self, seat):
        self._host(seat)
        dev = seat in self.dev  # without it, the first model plays as in training
        chosen = []
        for i in range(4):
            if self.people[i]:
                chosen.append(Seat(self.name(i)))
            else:
                chosen.append(Seat("AI", self.model(self.models[i] if dev else self.specs[0], dev and self.best_move)))
        count = 0
        for i, s in enumerate(chosen):
            if s.model:
                count += 1
                chosen[i] = s._replace(name=f"AI {count}" if sum(bool(x.model) for x in chosen) > 1 else "AI")
        save_to = None
        if self.games:
            save_to = self.games / f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}.json"
        advisor = None if self.specs[0] in BASELINES else self.model(self.specs[0])
        self.table = Table(chosen, secrets.randbits(31), self.target, save_to, advisor)
        self.match += 1

    def end(self, seat):
        self._host(seat)
        self.table = None

    def at_table(self, seat):
        if not self.table or self.table.seats[seat].model:
            raise ValueError("you are not at the table")
        return self.table

    def view(self, seat):
        now = time.monotonic()
        self.seen[seat] = now
        host, dev = seat == HOST_SEAT, seat in self.dev
        data = {
            "you": seat,
            "host": host,
            "match": self.match,
            "people": self.people,
            "names": [self.name(i) if self.people[i] else "AI" for i in range(4)],
            "named": bool(self.names[seat]),
            "here": [now - t < AWAY_AFTER if t else False for t in self.seen],
            "target": self.target,
            "dev": dev,
            "unlocked": seat in self.unlocked,
            "table": None,
        }
        if host:
            data |= {"keys": self.keys, "address": self.address}
        if dev:
            data |= {
                "players": [{"id": s, "label": _label(s)} for s in self.specs],
                "models": self.models,
                "best_move": self.best_move,
            }
        if self.table and not self.table.seats[seat].model:
            data["table"] = self.table.view(seat)
            if dev:
                data["table"]["aids"] = self.table.aids(seat)
                data["table"]["models"] = [s.model.name if s.model else None for s in self.table.seats]
        return data


def _handler(room):
    page = Path(__file__).with_name("game.html").read_bytes()
    icon = Path(__file__).with_name("icon.png").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        timeout = 60  # drops connections that stay silent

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

        def _answer(self, action):
            try:
                with room.lock:
                    # A custom header: other web sites cannot send it.
                    body = json.dumps(action(room.seat_of(self.headers.get("X-Seat-Key"))))
                self._send(200, body)
            except PermissionError as error:
                self._send(403, json.dumps({"error": str(error)}))
            except (ValueError, KeyError, TypeError) as error:
                self._send(400, json.dumps({"error": str(error)}))
            except Exception as error:  # a broken checkpoint, for example
                traceback.print_exc()
                self._send(500, json.dumps({"error": f"{type(error).__name__}: {error}"}))

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/" or url.path.startswith("/s/"):
                return self._send(200, page, "text/html; charset=utf-8")
            if url.path == "/icon.png":
                return self._send(200, icon, "image/png", "max-age=86400")
            if url.path == "/api/state":
                return self._answer(room.view)
            if url.path == "/api/review":
                deal = parse_qs(url.query).get("deal", ["0"])[0]
                return self._answer(lambda seat: room.at_table(seat).review(int(deal), seat in room.dev))
            self._send(404, "{}")

        def do_POST(self):
            size = self.headers.get("Content-Length") or "0"
            size = int(size) if size.isdigit() else 10**9
            if size > 10_000:
                return self._send(413, "{}")
            raw = self.rfile.read(size)

            def action(seat):
                data = json.loads(raw or b"{}")
                if not isinstance(data, dict):
                    raise ValueError("unknown request")
                if self.path == "/api/play":
                    room.at_table(seat).play(seat, int(data["action"]), int(data["t"]))
                elif self.path == "/api/next":
                    room.at_table(seat).next_deal(seat)
                elif self.path == "/api/flag":
                    room.at_table(seat).flag(seat, int(data["deal"]), int(data["move"]), data.get("note", ""))
                elif self.path == "/api/name":
                    room.set_name(seat, data["name"])
                elif self.path == "/api/dev":
                    room.set_dev(seat, bool(data["on"]), data.get("code"))
                elif self.path == "/api/setup":
                    room.set_up(seat, data)
                elif self.path == "/api/start":
                    room.start(seat)
                elif self.path == "/api/end":
                    room.end(seat)
                else:
                    raise ValueError("unknown request")
                return room.view(seat)

            self._answer(action)

    return Handler


def serve(room, host="127.0.0.1", port=8421, address=None, url=None):
    """Create the server. `address` is this computer on the local network. `url` is
    where others reach the game when that is somewhere else, such as a tunnel."""
    server = ThreadingHTTPServer((host, port), _handler(room))
    server.daemon_threads = True
    base = f"http://{address or host}:{server.server_address[1]}"
    # The key is part of the path, because a tunnel can show a page of its own
    # first and lose anything after a "#".
    room.links = [f"{base}/s/{key}" for key in room.keys]
    room.address = url.rstrip("/") if url else None
    return server
