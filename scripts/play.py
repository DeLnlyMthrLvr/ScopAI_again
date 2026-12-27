"""Play scopone in the browser, with people and computer players in any seat.

    python scripts/play.py                                # newest checkpoint of every run in runs/
    python scripts/play.py --model wandb:RUN_ID           # a checkpoint uploaded to W&B
    python scripts/play.py --lan                          # friends in the same network join
    python scripts/play.py --url https://...              # friends join through a tunnel to this port

A model is a checkpoint file, a folder of checkpoints or wandb:RUN_ID. Finished
deals are saved in runs/games.
"""
import argparse
import socket
import webbrowser
from pathlib import Path

from scopai.models import checkpoints, download
from scopai.server import Room, serve


def local_address():
    """Address of this computer on the home network."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("192.0.2.1", 1))  # sends nothing, only picks the network card
        return s.getsockname()[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", default=[], help="can be repeated")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="folder with training runs")
    parser.add_argument("--lan", action="store_true", help="let people on the same network join")
    parser.add_argument("--url", help="address of a tunnel to this port; it can also be pasted in the page")
    parser.add_argument("--port", type=int, default=8421)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    specs = []
    for spec in args.model:
        if spec.startswith("wandb:"):
            print(f"downloading {spec} ...", flush=True)
            spec = download(spec.removeprefix("wandb:"), args.runs / "downloads")
        elif not Path(spec).exists():
            parser.error(f"{spec} does not exist")
        specs.append(spec)
    folders = sorted({f.parent for f in args.runs.glob("**/[0-9]*.pkl")}, key=lambda d: -d.stat().st_mtime)
    specs += [checkpoints(d)[-1] for d in folders]
    specs = list(dict.fromkeys(map(str, specs)))

    address = local_address() if args.lan else None
    room = Room(specs, args.runs / "games")
    try:
        server = serve(room, "0.0.0.0" if args.lan else "127.0.0.1", args.port, address, args.url)
    except OSError as error:
        raise SystemExit(f"Cannot use port {args.port} ({error.strerror}). Is a game already running? Try --port 8422.")
    print(f"Open {room.links[0]}\nKeep this link to yourself. Ctrl+C stops the game.", flush=True)
    if not args.no_browser:
        webbrowser.open(room.links[0])
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
