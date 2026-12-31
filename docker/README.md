# The game on a server

Three containers: the game, a private dashboard with the saved games, and [Caddy](https://caddyserver.com) in front of both for HTTPS. Phones need HTTPS to keep the screen on and to share a table.

## What you need

- A server with Docker and the compose plugin, about 1 GB of free memory and 3 GB of disk. The AI thinks on the processor: with 2 cores a computer move takes about 2 seconds, and 4 seconds with two tables at once. More cores make it faster.
- On an Intel or AMD server the processor must offer AVX, otherwise JAX does not start. `grep -c avx /proc/cpuinfo` must not print 0.
- A name that points to the server (a DNS A record), and ports 80 and 443 open.

## Start

```
git clone https://github.com/DeLnlyMthrLvr/ScopAI_again.git && cd ScopAI_again
cp .env.example .env                 # then write DOMAIN and DASHBOARD_PASSWORD_HASH in it
docker compose up -d --build
docker compose logs scopone          # shows the dev code
```

The model has to be in `models/mixed1/` before the build. If it is not in git, copy it first, from your own computer:

```
scp -r models USER@SERVER:ScopAI_again/
```

The server then plays at `https://DOMAIN`. Friends open that address, write a name and join with the match code.

**Without a domain, to try it:** `docker compose up -d --build scopone` starts only the game, on port 8421 of the server itself. Reach it from your computer with `ssh -L 8421:localhost:8421 USER@SERVER` and open http://localhost:8421.

**With a web server already on ports 80 and 443:** start only `scopone` and `dashboard` in the same way. Let that web server pass `/dashboard` on to `127.0.0.1:8422` and everything else to `127.0.0.1:8421`.

## Dashboard

`https://DOMAIN/dashboard` shows how many games are saved, replays each of them card by card, and downloads one or all. It can read the games but not change them.

Make the password on your own computer, not on the server:

```
python scripts/dashboard.py --new-password
```

Keep the password, and put the printed `DASHBOARD_PASSWORD_HASH=...` line in `.env` on the server, then `docker compose up -d`. The hash does not reveal the password, so somebody else can run the server for you. Any user name works. Without a hash the dashboard stays closed.

**Behind a login of your own** (Authelia, a VPN): such a login can reject the dashboard's password as its own. Set `DASHBOARD_PASSWORD_HASH=none` to switch the password off. Then everybody who can reach port 8422 or `/dashboard` sees all games, so make sure that no public address leads there. The bundled Caddy does make it public.

Fetch all games from anywhere and add them to those on your computer (curl asks for the password):

```
curl -u me https://DOMAIN/dashboard/games.zip -o games.zip && unzip -o games.zip -d runs
```

The games are saved on the server, in the Docker volume `games`. The password protects them from everybody on the internet, but not from whoever administers the server: that person can always read the files. They hold the names that players typed and every card played.

`python scripts/dashboard.py` shows the games in your own `runs/` in the same way, without a password and only on your computer.

Every match is saved with the release it was played on, for example `v1.0.1`. The dashboard shows it next to the match and in its replay, and at the top the release that the server runs now. The build reads it from the git tag that is checked out, or from a downloaded release. If the dashboard says "unknown version", give it to the build yourself: `VERSION=v1.0.1 docker compose up -d --build`. Code after a release looks like `v1.0.1-3-gab12cd3`, 3 commits later.

## Later

| To do | Command |
|---|---|
| New version of the game | `git pull && docker compose up -d --build` |
| New model | put the checkpoint in `models/NAME/`, set `MODEL=NAME` in `.env`, then `docker compose up -d --build` |
| Copy the played games on the server itself | `docker compose cp scopone:/data/games ./games` |
| Change the dev code | set `DEV_CODE` in `.env`, then `docker compose up -d` |
| Connection problems | `docker compose exec scopone cat /data/game.log` |
| Stop | `docker compose down` (`down -v` also deletes the played games) |

The newest checkpoint in a model's folder plays. To compare models in dev mode, add another `--model=/models/NAME` line to `compose.yaml`.

A restart or an update ends the matches in progress. Finished deals and the dev code are kept.

If nobody plays a card for 15 minutes, the match ends with the score as it stands and its table is closed.

## Who can play

Anybody who finds the address can open a table and use the processor; there are at most 40 tables. The dev code has only 4 digits, with 5 tries per minute for everybody together. It does not open other people's cards: hands are shown only to somebody who is alone with the AI. The game runs without root rights and can write only to its data volume.

Checkpoints are Python pickles, which can run code when opened, so build only with your own.
