# ScopAI

An AI for **scopone scientifico**, written in Python with JAX. The aim is to beat strong club players, and to fill any empty seat so that one, two or three people can play a full table, with the AI as partner or opponent.

Status: engine, baselines, exact endgame solver and PPO self-play. The learner is checked on endgames and has had only a short trial on the full game.

## Setup

```
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Play

```
python scripts/play.py --model runs/main1       # a checkpoint, a folder or wandb:RUN_ID
python scripts/play.py --dev-code 1234          # choose the 4 digits for dev mode (kept)
python scripts/play.py --lan                    # others in the same network join
```

**On a server:** `docker compose up -d --build` runs the game with HTTPS on your own domain, and a private dashboard to replay and download the saved games, see [docker/README.md](docker/README.md).

## Rules implemented

- Four players, seats 0 and 2 against 1 and 3. Ten cards each, empty table.
- Redeal if any player has no figure (8, 9, 10), no denari, or all four cards of one rank. This happens in about 26% of random deals.
- Capturing is mandatory. An equal single card must be taken before any sum. With several options, the player chooses.
- An ace takes the whole table and never counts as scopa. On an empty table it goes to the player's own pile.
- The last play of the deal never counts as scopa. Cards left over go to the last team to capture.
- One point each: scopa, most cards, most denari, settebello, primiera. Ties score nothing.
- Napola: ace, 2, 3 of denari score 3, plus 1 for each card that continues the run.
- Match to 21 with a 2-point margin.
- Primiera: best card of each suit (7=21, 6=18, ace=16, 5=15, 4=14, 3=13, 2=12, figures=10). A team missing a suit loses the point; nobody scores on a tie or if both teams miss a suit.

## Layout

| File | Content |
|---|---|
| `src/scopai/cards.py` | Card numbering (0-39) |
| `src/scopai/actions.py` | Table of all 2,504 moves and the legality check |
| `src/scopai/engine.py` | Deal state, play, scoring, and what each seat may see |
| `src/scopai/players.py` | Baselines: random, greedy, careful |
| `src/scopai/evaluate.py` | Plays any mix of players, each deal twice with teams swapped |
| `src/scopai/endgame.py` | Exact solver for the last two tricks |
| `src/scopai/ppo.py` | Network and PPO self-play |
| `src/scopai/exam.py`, `exam.json`, `scripts/exam.py` | Fixed positions with the calculated value of every move |
| `src/scopai/mixed.py` | Tables with people, the earlier network and the one in training |
| `src/scopai/models.py` | Loads a player from a name, a checkpoint or W&B |
| `src/scopai/stats.py` | What happens in the games: scopas, aces, openings, matches |
| `src/scopai/replay.py`, `replay.html` | Page to step through games move by move |
| `src/scopai/table.py` | One match with people and computer players |
| `src/scopai/think.py`, `think.c` | Guess the hidden cards and play every move out |
| `src/scopai/people.py`, `scripts/fit_people.py` | How people play, learned from saved games |
| `src/scopai/server.py`, `game.html` | The same match in the browser |
| `src/scopai/art/` | Card decks, avatars and reactions of the game, and [where they come from](src/scopai/art/SOURCES.md) |
| `scripts/play.py` | Starts a game in the browser |
| `src/scopai/dashboard.py`, `dashboard.html`, `scripts/dashboard.py` | Private page with the saved games |
| `Dockerfile`, `compose.yaml`, `docker/` | The game on a server |
| `scripts/analyse.py` | Plays trained models against each other and reports how they play |
| `scripts/replay.py` | Writes a replay page for chosen players |
| `scripts/train.py` | Trains on the full game, saves checkpoints |
| `scripts/pod.sh` | Complete training job for a rented pod |
| `tests/reference.py` | Second, independent engine used to check the first |

Players receive only an `Observation`: their own hand and public information. They never see the full state.
