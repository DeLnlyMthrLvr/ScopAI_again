# ScopAI

An AI for **scopone scientifico**, written in Python with JAX. The aim is to beat strong club players, and to fill any empty seat so that one, two or three people can play a full table, with the AI as partner or opponent.

Status: rules engine, tests and simple baseline players. No learning yet.

## Setup

```
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Rules implemented

- Four players, seats 0 and 2 against 1 and 3. Ten cards each, empty table.
- Capturing is mandatory. An equal single card must be taken before any sum. With several options, the player chooses.
- An ace takes the whole table and never counts as scopa. On an empty table it goes to the player's own pile.
- The last play of the deal never counts as scopa. Cards left over go to the last team to capture.
- One point each: scopa, most cards, most denari, settebello, primiera. Ties score nothing.
- Napola: ace, 2, 3 of denari score 3, plus 1 for each card that continues the run.
- Match to 21 with a 2-point margin.
- Assumption to confirm: a team with no card in one of the suits cannot win primiera.

## Layout

| File | Content |
|---|---|
| `src/scopai/cards.py` | Card numbering (0-39) |
| `src/scopai/actions.py` | Table of all 2,504 moves and the legality check |
| `src/scopai/engine.py` | Deal state, play, scoring, and what each seat may see |
| `src/scopai/players.py` | Baselines: random, greedy, careful |
| `src/scopai/evaluate.py` | Plays any mix of players, each deal twice with teams swapped |
| `tests/reference.py` | Second, independent engine used to check the first |

Players receive only an `Observation`: their own hand and public information. They never see the full state.

## Baselines

Points per deal, 3,000 deals each played twice with teams swapped, standard error 0.06:

| Team A | Team B | A minus B |
|---|---|---|
| greedy + greedy | random + random | +6.94 |
| careful + careful | random + random | +7.68 |
| careful + careful | greedy + greedy | +4.01 |
| careful + greedy | greedy + greedy | +2.29 |

`greedy` maximises the 2024 shaped reward one move ahead. `careful` also counts cards to avoid leaving a scopa. Its known weakness is that it always leads an ace when it holds one.
