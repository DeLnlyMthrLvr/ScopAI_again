# ScopAI

An AI for **scopone scientifico**, written in Python with JAX. The aim is to beat strong club players, and to fill any empty seat so that one, two or three people can play a full table, with the AI as partner or opponent.

Status: engine, baselines, exact endgame solver and PPO self-play. The learner is checked on endgames and has had only a short trial on the full game.

## Setup

```
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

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
| `scripts/replay.py` | Writes a page to step through games move by move |
| `scripts/train.py` | Trains on the full game, saves checkpoints |
| `scripts/pod.sh` | Complete training job for a rented pod |
| `tests/reference.py` | Second, independent engine used to check the first |

Players receive only an `Observation`: their own hand and public information. They never see the full state.

## Baselines

Points per deal, 3,000 deals each played twice with teams swapped, standard error 0.06:

| Team A | Team B | A minus B |
|---|---|---|
| greedy + greedy | random + random | +6.93 |
| careful + careful | random + random | +7.68 |
| careful + careful | greedy + greedy | +4.03 |
| careful + greedy | greedy + greedy | +2.37 |

`greedy` maximises the 2024 shaped reward one move ahead. `careful` also counts cards to avoid leaving a scopa. Its known weakness is that it always leads an ace when it holds one.

`make_careful_player(read_openings=True)` also treats a card laid in the first round as a sign that its player holds another of that rank, so partners can notice that they own all four. It is worth +0.04 (se 0.05), so no measurable gain for a player that looks only one move ahead.

## Is the learner correct?

With two tricks left there are 2,520 possible deals, so the game can be solved exactly. The table shows how many points the best single player could gain by deviating (0 = nobody can improve). Positions come from careful play.

| Position | Random | Careful | PPO, 100 updates | Exact solver |
|---|---|---|---|---|
| 1 | 0.93 | 0.57 | 0.06 | 0.00 |
| 2 | 0.65 | 0.55 | 0.19 (0.07 after 400) | 0.00 |
| 3 | 0.22 | 0.11 | 0.03 | 0.00 |
| 4 | 0.61 | 0.70 | 0.02 | 0.00 |
| 5 | 0.57 | 0.67 | 0.11 | 0.00 |

This rules out gains by one player alone. Gains by two partners changing together are only bounded from above (`Report.team_gain_bound`).

Full game, trial on two CPU cores (38,400 deals, 23 minutes), PPO pair against: random +7.4, greedy +3.1, careful -0.7 (se about 0.15).

## Training

```
pip install -e ".[dev,wandb]" "jax[cuda12]"
wandb login
python scripts/train.py --out runs/first --wandb
```

Without `--wandb` the same numbers are only printed. On a machine without internet, set `WANDB_MODE=offline` and later run `wandb sync` on the folder it names.

| Measure | Meaning |
|---|---|
| `eval/greedy`, `eval/careful` | Points per deal against that pair, with `_se` as standard error. The number that matters. |
| `train/entropy` | How varied the play is. It should fall slowly, not collapse to 0 early. |
| `train/explained_variance` | How well the critic predicts the result. 1 is perfect, 0 is useless. |
| `train/kl`, `train/clip_fraction` | How much each update changes the policy. Spikes mean unstable training. |
| `train/value_loss`, `train/grad_norm` | Critic error and gradient size. |
| `speed/deals_per_second` | Training speed, without evaluation time. The first value includes compiling. |

Every checkpoint is also uploaded to Weights & Biases, so it survives the rented machine. Use `--no-upload` to keep checkpoints local.

### Limited budget and resuming

`--hours 3` trains for three hours whatever the speed, and still lowers the learning rate and entropy to the end. `--resume` continues from the last checkpoint in `--out`. Time already used counts, so repeat the same command to finish an interrupted run, or raise `--hours` to extend one.

On Runpod, `scripts/pod.sh` does the whole job and then exits. Use it as the container start command with the restart policy "Restart on failure", so the pod stops by itself. Terminate the pod afterwards, because a stopped pod still pays for its disk.
