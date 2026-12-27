"""Small web server for playing in the browser. Standard library only.

Each seat has its own secret key, part of that person's link. A key opens only
that seat, and only the first one (the host) can start a match.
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


def _label(spec):
    """"careful", or "main1, update 41000" for a checkpoint file."""
    if spec in BASELINES:
        return f"{spec} (simple)"
    path = Path(spec).resolve()
    return f"{path.parent.name}, update {path.stem.lstrip('0') or 0}" if path.suffix == ".pkl" else path.name


class Room:
    """The table being played, the people allowed in and the models on offer."""

    def __init__(self, specs=(), games=Path("runs/games")):
        self.specs = [str(s) for s in specs] + list(BASELINES)  # only these can be loaded
        self.games = Path(games) if games else None
        self.keys = [secrets.token_urlsafe(12) for _ in range(4)]
        self.links = []  # filled by serve()
        self.address = None  # where other people reach the game, if known
        self.seen = [0.0] * 4  # when each seat last asked for the state
        self.table = None
        self.match = 0
        self.lock = threading.RLock()
        self.loaded = {}

    def seat_of(self, key):
        for seat, k in enumerate(self.keys):
            if secrets.compare_digest(k.encode(), str(key or "").encode()):
                return seat
        raise PermissionError("this link is not valid")

    def model(self, spec, best_move):
        if spec not in self.specs:
            raise ValueError("unknown player")
        if (spec, best_move) not in self.loaded:
            self.loaded[spec, best_move] = load(spec, best_move)
        return self.loaded[spec, best_move]

    def start(self, seats, target, best_move):
        """seats: four of {"name": ..., "player": "person" or a model on offer}."""
        if len(seats) != 4 or seats[HOST_SEAT]["player"] != "person":
            raise ValueError("the host plays in the first seat")
        if target not in (None, 11, 21):
            raise ValueError("unknown match length")
        chosen = []
        for i, s in enumerate(seats):
            if s["player"] == "person":
                chosen.append(Seat(str(s.get("name") or "").strip()[:20] or f"Player {i + 1}"))
            else:
                model = self.model(s["player"], bool(best_move))
                chosen.append(Seat(model.name, model))
        if len({s.model.name for s in chosen if s.model}) == 1:  # the name matters only to tell them apart
            chosen = [s._replace(name="AI") if s.model else s for s in chosen]
        names = [s.name for s in chosen]
        for i, s in enumerate(chosen):  # "AI 2" for the second of the same name
            if names.count(s.name) > 1:
                chosen[i] = s._replace(name=f"{s.name} {names[: i + 1].count(s.name)}")
        save_to = None
        if self.games:
            save_to = self.games / f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}.json"
        table = Table(chosen, secrets.randbits(31), target, save_to)
        self.table, self.match = table, self.match + 1

    def view(self, seat):
        host = seat == HOST_SEAT
        now = time.monotonic()
        self.seen[seat] = now
        data = {"you": seat, "host": host, "match": self.match, "table": None}
        data["here"] = [now - t < AWAY_AFTER if t else False for t in self.seen]
        if host:
            players = [{"id": s, "label": _label(s)} for s in self.specs]
            data |= {"players": players, "keys": self.keys, "address": self.address}
        if self.table and not self.table.seats[seat].model:
            data["table"] = self.table.view(seat)
        return data


def _handler(room):
    page = Path(__file__).with_name("table.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        timeout = 60  # drops connections that stay silent

        def log_message(self, *args):
            pass

        def _send(self, status, body, kind="application/json"):
            body = body if isinstance(body, bytes) else body.encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def _answer(self, action):
            try:
                with room.lock:
                    # A custom header: other web sites cannot send it.
                    seat = room.seat_of(self.headers.get("X-Seat-Key"))
                    kind, body = action(seat)
                self._send(200, body, kind)
            except PermissionError as error:
                self._send(403, json.dumps({"error": str(error)}))
            except (ValueError, KeyError, TypeError) as error:
                self._send(400, json.dumps({"error": str(error)}))
            except Exception as error:  # a broken checkpoint, for example
                traceback.print_exc()
                self._send(500, json.dumps({"error": f"{type(error).__name__}: {error}"}))

        def _table(self, seat):
            if not room.table or room.table.seats[seat].model:
                raise ValueError("you are not at the table")
            return room.table

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/" or url.path.startswith("/s/"):
                return self._send(200, page, "text/html")
            if url.path == "/api/state":
                return self._answer(lambda seat: ("application/json", json.dumps(room.view(seat))))
            if url.path == "/api/review":
                deal = parse_qs(url.query).get("deal", ["0"])[0]
                return self._answer(lambda seat: ("text/html", self._table(seat).review(int(deal), seat)))
            self._send(404, "{}")

        def do_POST(self):
            size = self.headers.get("Content-Length") or "0"
            size = int(size) if size.isdigit() else 10**9
            if size > 10_000:
                return self._send(413, "{}")
            raw = self.rfile.read(size)

            def action(seat):
                data = json.loads(raw or b"{}")
                if self.path == "/api/start":
                    if seat != HOST_SEAT:
                        raise PermissionError("only the host can start a match")
                    room.start(data["seats"], data["target"], data.get("best_move"))
                elif self.path == "/api/play":
                    self._table(seat).play(seat, int(data["action"]), int(data["t"]))
                elif self.path == "/api/next":
                    self._table(seat).next_deal(seat)
                else:
                    raise ValueError("unknown request")
                return "application/json", json.dumps(room.view(seat))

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
