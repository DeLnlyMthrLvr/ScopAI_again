"""Play scopone in the browser, with people and computer players in any seat.

    python scripts/play.py                                # newest checkpoint of every run in runs/
    python scripts/play.py --model wandb:RUN_ID           # a checkpoint uploaded to W&B
    python scripts/play.py --lan                          # friends in the same network join
    python scripts/play.py --url https://...              # friends join through a tunnel to this port

A model is a checkpoint file, a folder of checkpoints or wandb:RUN_ID. The first
one plays unless dev mode chooses others. Finished deals are saved in runs/games.
Everybody opens the same address. Each phone opens a table of its own or joins a
friend's table with its match code. The dev code stays the same (runs/table.json).
"""
import argparse
import socket
import webbrowser
from pathlib import Path

from scopai.models import checkpoints, download
from scopai.server import House, save_codes, saved_codes, serve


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
    parser.add_argument("--host", help="address to listen on, for example 0.0.0.0 in a container")
    parser.add_argument("--url", help="address of a tunnel to this port; it can also be pasted in the page")
    parser.add_argument("--port", type=int, default=8421)
    parser.add_argument("--dev-code", help="set the 4 digits that open dev mode; kept for the next games")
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
    private = args.runs / "table.json"
    known = saved_codes(private)
    if args.dev_code:
        if not (len(args.dev_code) == 4 and args.dev_code.isdigit() and args.dev_code.isascii()):
            parser.error("--dev-code needs 4 digits")
        known["code"] = args.dev_code
        save_codes(private, known)
    house = House(specs, args.runs / "games", known["code"], known["secret"])
    try:
        server = serve(house, args.host or ("0.0.0.0" if args.lan else "127.0.0.1"), args.port, address, args.url)
    except OSError as error:
        raise SystemExit(f"Cannot use port {args.port} ({error.strerror}). Is a game already running? Try --port 8422.")
    print(f"Dev code: {known['code']}", flush=True)
    try:  # now, so that the first deal does not have to wait
        house.shared.thinker(house.shared.specs[0])
    except RuntimeError as error:
        print(f"The AI plays without thinking first: {error}")
    print(f"On this computer: {server.address}")
    if args.url or args.lan:
        print(f"On phones: {house.shared.address}")
    else:
        print(f"On phones: forward port {args.port} in VS Code, make it Public and share that address")
    print("Ctrl+C stops the game.", flush=True)
    if not args.no_browser:
        webbrowser.open(server.address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
