"""Private page about the saved games: how many there are, replays and a download.

It runs apart from the game and only reads the files that the game writes. Every
request needs the password, unless it is switched off because another login stands
in front. The server knows only a hash of it, so whoever runs the
server cannot look it up there. No cookies and no forms: the browser asks for the
password and sends it along (HTTP Basic), so use it only behind HTTPS.
"""
import base64
import hashlib
import hmac
import io
import json
import secrets
import time
import zipfile
from functools import lru_cache
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, urlsplit

import numpy as np

from . import engine, replay
from .version import version

ROOT = "/dashboard"
_POLICY = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src https://fonts.gstatic.com; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)


def new_password():
    """A password that cannot be guessed, and what the server has to know about it."""
    password = "-".join(secrets.token_hex(3) for _ in range(5))  # 120 random bits, so a plain hash is enough
    return password, hash_of(password)


def hash_of(password):
    return hashlib.sha256(password.encode()).hexdigest()


# --- the saved games --------------------------------------------------------


@lru_cache(4096)
def _load(path, changed, size):
    return json.loads(path.read_text(encoding="utf-8"))


def load(path):
    """A saved match, read again only when the file has changed."""
    info = path.stat()
    return _load(path, info.st_mtime_ns, info.st_size)


def summary(path):
    match = load(path)
    deals, seats = match["deals"], match["seats"]
    score = deals[-1]["score"]
    person = [s["model"] is None for s in seats]
    started = time.strptime(match["started"], "%Y-%m-%d %H:%M:%S")
    target = match["target"]
    return {
        "id": path.stem,
        "version": match.get("version", ""),  # matches played before this was saved do not have it
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.mktime(started))),
        "teams": [[(_shown(seats[i]), seats[i]["model"]) for i in (t, t + 2)] for t in (0, 1)],
        "score": score,
        "target": target,
        "over": target is None or int(engine.match_winner(np.array(score), target)) >= 0,
        "ended": "ended" in match,  # stopped because nobody played on
        "deals": len(deals),
        "flags": len(match.get("flags", ())),
        "by_people": sum(person[(d["leader"] + t) % 4] for d in deals for t in range(40)),
    }


def summaries(folder):
    """All matches, newest first, and the names of files that cannot be read."""
    good, bad = [], []
    for path in sorted(Path(folder).glob("*.json"), reverse=True):
        try:
            good.append(summary(path))
        except (ValueError, KeyError, IndexError, TypeError, OSError):
            bad.append(path.name)
    return good, bad


def _shown(seat):
    """The AI has names like people, so say who is one. Old matches have "AI 1" and the like."""
    name = seat["name"]
    return name if seat["model"] is None or name.split(" ")[0] == "AI" else f"{name} (AI)"


@lru_cache(32)
def _replay_page(path, changed, size):
    match = _load(path, changed, size)
    names, flags, games = [_shown(s) for s in match["seats"]], {}, []
    for f in match.get("flags", ()):
        flags.setdefault((f["deal"], f["move"]), []).append(f"Flagged by {f['by']}: {f['note'] or 'no note'}")
    for i, deal in enumerate(match["deals"], 1):
        start = engine.from_hands(np.array(deal["hands"]), deal["leader"])
        a, b = deal["score"]
        game = replay.record(start, deal["actions"], names, title=f"Deal {i}, {a}:{b}")
        for t, move in enumerate(game["moves"], 1):
            move["notes"] = flags.get((i, t), [])
            thought = deal.get("thoughts", {}).get(str(t))
            if thought:
                move["notes"].append(f"Thinking changed this card, expected gain {thought['gain']:+.1f} points.")
        games.append(game)
    note = "Version " + (match.get("version") or "not saved")
    return replay.page(games, back=ROOT, note=note)


def replay_page(path):
    info = path.stat()
    return _replay_page(path, info.st_mtime_ns, info.st_size)


def archive(folder):
    """All saved games in one zip file. Unpacked in runs/ they join the games there."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(Path(folder).glob("*.json")):
            z.write(path, f"games/{path.name}")
    return out.getvalue()


# --- the page ---------------------------------------------------------------


def _team(players, points, other, over):
    names = " + ".join(f'<span class="{"ai" if model else "person"}">{escape(name)}</span>' for name, model in players)
    return f'<div class="team{" won" if over and points > other else ""}"><span>{names}</span><b>{points}</b></div>'


def _row(m):
    a, b = m["score"]
    kind = "Single deal" if m["target"] is None else f"To {m['target']}"
    deals = f"{m['deals']} deal{'s' * (m['deals'] != 1)}"
    facts = [kind + ("" if m["over"] else ", stopped early" if m["ended"] else ", not finished"), deals]
    if m["flags"]:
        facts.append(f'<em>{m["flags"]} flagged</em>')
    models = sorted({model for team in m["teams"] for _, model in team if model})
    made = " · ".join([m["version"] or "version not saved", ", ".join(models) or "no AI"])
    link = quote(m["id"])
    return (
        f'<li><div class="when"><time datetime="{m["started"]}">{m["started"][:16].replace("T", " ")} UTC</time>'
        f'<small>{" · ".join(facts)}</small><small>{escape(made)}</small></div>'
        f'<div class="score">{_team(m["teams"][0], a, b, m["over"])}{_team(m["teams"][1], b, a, m["over"])}</div>'
        f'<div class="do"><a class="btn go" href="{ROOT}/replay/{link}">Replay</a>'
        f'<a class="btn" href="{ROOT}/games/{link}.json" download aria-label="Download this match">File</a></div></li>'
    )


def overview(folder):
    matches, bad = summaries(folder)
    people = {name for m in matches for team in m["teams"] for name, model in team if model is None}
    tiles = [
        ("Matches", len(matches)),
        ("Deals", sum(m["deals"] for m in matches)),
        ("People", len(people)),
        ("Cards played by people", sum(m["by_people"] for m in matches)),
    ]
    parts = {
        "TILES": "".join(f"<div><dt>{name}</dt><dd>{n:,}</dd></div>" for name, n in tiles),
        "ROWS": "".join(map(_row, matches)) or '<li class="none">No deal has been finished yet.</li>',
        "VERSION": f"The server runs {escape(version() or 'an unknown version')}",
        "BAD": f'<p class="bad">Cannot read: {escape(", ".join(bad))}</p>' if bad else "",
    }
    page = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8").split("<!--")
    return page[0] + "".join(parts[name] + rest for name, rest in (p.split("-->", 1) for p in page[1:]))


# --- the server -------------------------------------------------------------


def _handler(folder, password_hash):
    folder = Path(folder)

    def allowed(header):
        if password_hash is None:
            return True
        try:
            kind, value = header.split(" ", 1)
            password = base64.b64decode(value).decode().partition(":")[2]  # any user name will do
        except ValueError:
            return False
        return kind.lower() == "basic" and hmac.compare_digest(hash_of(password), password_hash)

    def saved(name):
        """The file of a match, only if it is one of the saved games."""
        return next((p for p in folder.glob("*.json") if p.stem == name), None)

    class Handler(BaseHTTPRequestHandler):
        timeout = 60

        def log_message(self, *args):
            pass

        def _send(self, status, body, kind="text/html; charset=utf-8", **headers):
            body = body if isinstance(body, bytes) else body.encode()
            self.send_response(status)
            headers = {
                "Content-Type": kind,
                "Content-Length": str(len(body)),
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": _POLICY,
            } | {k.replace("_", "-"): v for k, v in headers.items()}
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if password_hash == "":
                return self._send(503, "The dashboard is closed: set DASHBOARD_PASSWORD_HASH first.", "text/plain")
            if not allowed(self.headers.get("Authorization") or ""):
                ask = 'Basic realm="Scopone dashboard", charset="UTF-8"'
                return self._send(401, "Password needed.", "text/plain", WWW_Authenticate=ask)
            path = urlsplit(self.path).path.rstrip("/")
            if path in ("", ROOT):
                return self._send(200, overview(folder))
            if path == f"{ROOT}/games.zip":
                name = time.strftime("scopone-games-%Y%m%d.zip")
                attached = f'attachment; filename="{name}"'
                return self._send(200, archive(folder), "application/zip", Content_Disposition=attached)
            place, _, name = path.rpartition("/")
            if place == f"{ROOT}/replay" and saved(name):
                return self._send(200, replay_page(saved(name)))
            if place == f"{ROOT}/games" and saved(name.removesuffix(".json")):
                return self._send(200, saved(name.removesuffix(".json")).read_bytes(), "application/json")
            self._send(404, "Not found.", "text/plain")

    return Handler


def serve(folder, password_hash, host="127.0.0.1", port=8422):
    """password_hash: see new_password. "" keeps everybody out, None needs no password."""
    server = ThreadingHTTPServer((host, port), _handler(folder, password_hash))
    server.daemon_threads = True
    return server
