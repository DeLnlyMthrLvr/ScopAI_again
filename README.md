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

Made for iPhones held upright. Everybody opens the same address and writes a name. **New table** opens a table of your own with a new match code: play alone with the AI, or give the code to friends. **Join** takes you to a friend's table. Any number of tables can be played at the same time, up to 40. The AI plays the empty seats. The second person to join is the partner of the first; press "Sit here" to change seats. Anybody at the table can deal. Tap a card to raise it, then tap it again, swipe it up or press the button. On your turn your cards light up, and the light starts to pulse if you have not played after 15 seconds. In the last round your only card plays itself, unless it can capture in more than one way. For full screen, press Share in Safari and choose Add to Home Screen.

**Friends elsewhere, with VS Code:** start the game, open the Ports view, choose "Forward a Port" and enter 8421. Right-click the port and set Port Visibility to Public, otherwise friends must sign in with your GitHub account. Share the forwarded address; the Invite button at a table sends a link with its match code. The first time, friends see a Microsoft warning page and press Continue.

**On a server:** `docker compose up -d --build` runs the game with HTTPS on your own domain, and a private dashboard to replay and download the saved games, see [docker/README.md](docker/README.md).

Somebody who closed the page gets the seat back with the same code and name, also in the middle of a match. That works for anybody who types the name of a person who is away, so share the address only with people you trust. After a restart of the game, open pages sit down at their table again by themselves, but a match in progress is lost. With `--lan`, use a network you trust, because the connection is not encrypted.

**Normal mode** shows the game and, on your turn, what the AI would play with your cards. This uses only what you can know, so it also works with friends at the table. Each person can turn Suggestions on in the menu; they are off at first. The first model on offer plays.

**The AI thinks before it plays:** it guesses the hidden cards from what everybody played and tries every move to the end (`think.py`), about a second per card. It expects computers to play like the network and people to play like people: `people.py` holds a small model of that, fitted to saved games. Gain in points per deal, in simulation: about +1.3 for one AI among AIs, +1.5 for a pair of AIs against two people-like players (+0.1 when it took people for computers). This needs a C compiler (on a Mac: `xcode-select --install`); without one the network plays alone. "Suggested" shows the network alone, without thinking.

**Dev mode** (menu, then the 4-digit code) adds:
- the choice of model for each AI seat, and whether it mixes its moves or always plays the likeliest;
- looking back at a deal with the chance the model gave to each move, and Flag to mark a strange move with a note;
- a switch to turn thinking off;
- looking back, "Thinking +0.9" marks a card that thinking changed, with the expected gain;
- a small chart above your cards with the chance the model gives to each of them;
- all hands open and the cards already played, only while you are alone with the AI. The server refuses them when another person is at the table.

Finished deals and flags are saved in `runs/games`. After more matches with people, `python scripts/fit_people.py --model FILE` learns from them how people play and writes `runs/people.json`, which the next game uses. Moves made with Suggestions on do not count, because they may be the AI's. Connection problems are noted in `runs/game.log`, with names but without codes or cards. If W&B looks in the wrong account, give the full name: `wandb:ENTITY/scopai/checkpoint-RUN_ID:latest`. Checkpoints are Python pickles, which can run code when opened, so load only your own.

## Test trained models

### The exam

```
python scripts/exam.py runs/main1 runs/mixed careful     # points given away per decision, lower is better
python scripts/exam.py --think runs/main1                # the same network when it thinks first
```

300 fixed positions, half from saved games and half from simulated tables. In each, the value of every move was calculated by guessing the hidden cards 40,000 times and playing every move out 1,500 times. The mark is how much worse a player's choice is than the best move, on average. It is a coarse test: it separates networks (about 0.27) from simple players (careful 0.48, random 1.02), but its error of 0.02 to 0.03 hides differences between good networks. It rates the 18-minute speed test like main1, which is 0.5 to 1 point per deal better. For those use `eval/people`, `eval/partner` and `eval/rival`. The values are estimates made with one network (the judge), so they lean a little towards its way of playing. `--build 300 --judge MODEL` makes a new exam.

### Whole games

```
python scripts/analyse.py runs/main1 runs/main2 careful     # everyone against everyone
python scripts/analyse.py --history wandb:RUN_ID            # did a run keep improving?
python scripts/analyse.py --history wandb:RUN_ID --wandb    # the same, drawn in W&B
```

`--history` plays the last checkpoint against up to `--count` earlier ones. If "last v this" is still clearly above zero for recent checkpoints, the run was still improving, even when the scores against the simple players are flat.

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
| `scripts/play.py` | Starts a game in the browser |
| `src/scopai/dashboard.py`, `dashboard.html`, `scripts/dashboard.py` | Private page with the saved games |
| `Dockerfile`, `compose.yaml`, `docker/` | The game on a server |
| `scripts/analyse.py` | Plays trained models against each other and reports how they play |
| `scripts/replay.py` | Writes a replay page for chosen players |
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

Without `--wandb` only the main numbers are printed. On a machine without internet, set `WANDB_MODE=offline` and later run `wandb sync` on the folder it names.

| Measure | Meaning |
|---|---|
| `eval/greedy`, `eval/careful` | Points per deal against that pair, with `_se` as standard error. The number that matters. |
| `train/entropy` | How varied the play is. It should fall slowly, not collapse to 0 early. |
| `train/explained_variance` | How well the critic predicts the result. 1 is perfect, 0 is useless. |
| `train/kl`, `train/clip_fraction` | How much each update changes the policy. Spikes mean unstable training. |
| `train/value_loss`, `train/grad_norm` | Critic error and gradient size. |
| `speed/deals_per_second` | Training speed, without evaluation time. The first value includes compiling. |

### At tables with people

```
python scripts/train.py --out runs/mixed --mixed --start-from wandb:RUN_ID --lr 2e-4 --entropy 0.005 --critic-first 100 --wandb
```

`--mixed` continues from an earlier network and mixes the tables: self-play, two simulated people as opponents, a person as partner, and the earlier network as opponent (`mixed.py`). Every simulated person plays a little differently. Three numbers count, always measured on the same deals:

| Measure | Table |
|---|---|
| `eval/people` | two AIs against two people |
| `eval/partner` | an AI with a person as partner, against two of the earlier AI |
| `eval/rival` | two AIs against two of the earlier AI |

`gain/...` is the same minus what the earlier network gets, so 0 means no progress. `eval/exam` is the mark in the exam below, lower is better. The people are simulated: a gain here is a good sign for games with real people, not a proof. `--must-gain 0.2 --by 1` stops the run after an hour if the gain against people is below 0.2.

Every checkpoint is also uploaded to Weights & Biases, so it survives the rented machine. Use `--no-upload` to keep checkpoints local.

### How it plays

Every evaluation also logs what happens in the games. `games/` is the model against itself, `vs_greedy/` and `vs_careful/` are its games against those pairs.

| In W&B | Meaning |
|---|---|
| `games/scopas_per_deal`, `games/scopas_per_match` | Scopas of both teams together. A match goes to 21. |
| `games/deals_per_match`, `games/points_per_deal` | Match length, and points of both teams together. |
| `games/leader_edge` | Points per deal that the team playing first gains (negative: loses). |
| `games/opening_from_pair_share` | When the first card is not an ace, how often its player holds another of that rank. |
| `games/opening_ace_share` | How often the deal opens with an ace. |
| `games/ace_wasted_share`, `ace_cards_taken`, `ace_round` | Aces played on an empty table, cards taken per ace, and round (1-10) in which aces are played. |
| `games/open_tables_per_deal` | Tables left with a total of 2 to 10, which one card can sweep. |
| `games/open_table_punished_share` | How often the next player then makes scopa. |
| `games/sum_capture_share`, `cards_per_capture` | Captures of several cards, and cards won per capture, the played card included. |
| `games/settebello_round` | Round in which the settebello is captured. |
| `vs_*/match_win_rate` | Share of matches won, counted over `vs_*/matches` matches. Expect one or two percentage points of noise. |
| `vs_*/scopas_made`, `scopas_conceded` | Scopas per deal, for and against. |
| `vs_*/edge_*` | Where the lead comes from: points per deal gained on scopas, cards, denari, settebello, primiera and napola. |
| `samples/games` | Four sample games to step through, with the chance of each move. The cards are the same at every checkpoint. |

Runs trained before these numbers existed can get them with `scripts/analyse.py --history wandb:RUN_ID --wandb`, which writes to a separate run.

### Limited budget and resuming

`--hours 3` trains for three hours whatever the speed, and still lowers the learning rate and entropy to the end. `--resume` continues from the last checkpoint in `--out`. Time already used counts, so repeat the same command to finish an interrupted run, or raise `--hours` to extend one.

On Runpod, `scripts/pod.sh` does the whole job and then exits. Use it as the container start command with the restart policy "Restart on failure", so the pod stops by itself. Terminate the pod afterwards, because a stopped pod still pays for its disk.
