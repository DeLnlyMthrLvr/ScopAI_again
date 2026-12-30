"""Private page with the saved games: how many, replays, and a download.

    python scripts/dashboard.py                   # the games in runs/, only on this computer
    python scripts/dashboard.py --new-password    # make a password for the server

On a server it needs the hash that --new-password prints, in DASHBOARD_PASSWORD_HASH.
The word "none" there opens it without a password: only behind a login of your own.
"""
import argparse
import os
import re
from pathlib import Path

from scopai.dashboard import ROOT, new_password, serve


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="folder of the game")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on, for example 0.0.0.0 in a container")
    parser.add_argument("--port", type=int, default=8422)
    parser.add_argument("--new-password", action="store_true", help="print a password and its hash, then stop")
    args = parser.parse_args()

    if args.new_password:
        password, mark = new_password()
        print(f"Password, for you only (any user name will do):\n\n  {password}\n")
        print(f"Line for the .env file on the server:\n\n  DASHBOARD_PASSWORD_HASH={mark}\n")
        return
    mark = os.environ.get("DASHBOARD_PASSWORD_HASH", "").strip()
    if mark not in ("", "none") and not re.fullmatch("[0-9a-f]{64}", mark):
        parser.error("DASHBOARD_PASSWORD_HASH is not a hash made by --new-password")
    here_only = args.host == "127.0.0.1"
    is_open = mark == "none" or (here_only and not mark)
    server = serve(args.runs / "games", None if is_open else mark, args.host, args.port)
    if is_open:
        print("No password: open to " + ("this computer only" if here_only else "everybody who can reach it"))
    elif not mark:
        print("Closed: DASHBOARD_PASSWORD_HASH is not set")
    print(f"Dashboard: http://{args.host}:{args.port}{ROOT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
