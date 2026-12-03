# REWIND: Team Trajectory Generation and Risk-Aware Recommendation for Teamfights

The six human-evaluation tasks (A–F), as shown to the raters: a 32-frame lead-up of recorded play, then the comparison window (recorded or recommended movement) ending at the first death. Details in [`human_eval/`](human_eval/).

| | |
|---|---|
| **Task A · Real or AI**<br><img src="human_eval/figures/taskA.gif" alt="Task A" width="100%"> | **Task B · Blind comparison**<br><img src="human_eval/figures/taskB.gif" alt="Task B" width="100%"> |
| **Task C · Labeled comparison**<br><img src="human_eval/figures/taskC.gif" alt="Task C" width="100%"> | **Task D · Executability**<br><img src="human_eval/figures/taskD.gif" alt="Task D" width="100%"> |
| **Task E · Teamfight or not**<br><img src="human_eval/figures/taskE.gif" alt="Task E" width="100%"> | **Task F · Who dies?**<br><img src="human_eval/figures/taskF.gif" alt="Task F" width="100%"> |

Code, data and human-evaluation material for REWIND. The repository covers the whole pipeline of the paper:

| Component | Package | Script | Notebook |
|---|---|---|---|
| Teamfight risk model (TFGN) and the Table 1 variants (GCN, Set Transformer, no temporal module) | `rewind/tfgn` | `scripts/train_tfgn.py` | `02_train_tfgn.ipynb` |
| Table 1 baselines (HP@k, kNN-spatial, decision tree, tuned XGBoost) and calibration | `rewind/tfgn/baselines.py`, `calibrate.py` | `scripts/table1_baselines.py` | `02_train_tfgn.ipynb` |
| Trajectory generator (DTG) and its ablations (no champion conditioning, no player attention, no guidance) | `rewind/dtg` | `scripts/train_generator.py` | `03_train_dtg.ipynb` |
| Table 2 comparison generators: VBD-style, AR-Token, CVAE, CVAE+Barrier, GVRNN | `rewind/generators` | `scripts/train_generator.py` | `04_train_generators.ipynb` |
| Generation metrics (minJADE, minJFDE, Pt-wall, speed violation, ghosting, nearest-neighbour W1, team-scale rate, diversity, vitals MAE) on all 8,628 test windows | `rewind/eval` | `scripts/eval_generation.py` | `05_eval_generation.ipynb` |
| Risk-aware recommendation (Section 4.3): candidate generation, counterfactual scoring, Utility Score, selection, team-scale restriction, presets | `rewind/recommend` | `scripts/recommend.py` | `06_recommendation.ipynb` |
| Human evaluation: tasks A–F, stimuli, offline demo, study guide | `human_eval/` | `human_eval/demo/serve.py` | `07_human_eval.ipynb` |

## Installation

```
python -m venv .venv && source .venv/bin/activate
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pytest -q
```

Python 3.10, PyTorch 2.4.1 (CUDA 12.1). The tests run on the CPU in about a minute; tests that need the fight data are skipped when it is absent.

## Data

This repository holds the code only. Because Riot's policies do not explicitly permit redistributing replay-derived data, the fight tensors, trajectory segments, window index, alignment records, training statistics and model checkpoints are not distributed. The code reads them from `data/` (or from `REWIND_DATA=/path/to/data`) and writes outputs to `results/` (or `REWIND_RESULTS=/path/to/outputs`); `rewind/config.py` and `rewind/io.py` define the expected layout. Match identifiers in the code and notebooks are anonymous (`M####`).

The split is the match-level split of the paper: 14,101 / 1,755 / 1,871 teamfights (train / validation / test), 8,628 test windows for generation metrics, and the 1,871 test fights for the recommendation experiment.

## Reproduction

All commands run from the repository root with the data in `data/` (outputs go to `results/`).

### TFGN and Table 1

```
python scripts/train_tfgn.py --arch tfgn --seed 42          # ~20 min on one GPU; evaluates on all 1,871 test fights
python scripts/train_tfgn.py --arch gcn --seed 42
python scripts/train_tfgn.py --arch settrans --seed 42
python scripts/train_tfgn.py --arch notemp --seed 42
python scripts/train_tfgn.py --arch tfgn --seed 42 --mask 23   # feature ablation: channel filled with the training median
python scripts/table1_baselines.py --seeds 42 1 2 3 4 5 6 7 8 9
```

Training uses the α-balanced focal loss only (α = 0.6, γ = 2.5), AdamW (lr 3e-4, weight decay 0.01), 3 warm-up epochs then cosine decay over 50 epochs, batch 64, an EMA of the weights (0.999), and keeps the epoch with the highest validation F1 at threshold 0.5. Metrics: precision, recall, accuracy, F1 (threshold 0.5), average precision, AUC, victim recall@1. Checkpoints are written to `results/tfgn/ckpt_{arch}_s{seed}.pt` together with a metrics JSON and the test logits.

### DTG, ablations and the comparison generators

```
python scripts/train_generator.py --gen diff --seed 42            # DTG, joint positions + health + resource
python scripts/train_generator.py --gen diff_nochamp --seed 42    # ablation: no champion conditioning
python scripts/train_generator.py --gen diff_noagent --seed 42    # ablation: no player attention
python scripts/train_generator.py --gen vbd_joint --seed 42       # VBD-style
python scripts/train_generator.py --gen ar_token --seed 42        # AR-Token (builds the token codebook if absent)
python scripts/train_generator.py --gen cvae_flat --seed 42       # CVAE; CVAE+Barrier is inference-time projection of the same model
python scripts/train_generator.py --gen gvrnn --seed 42
```

`diff_noguid` needs no training: it samples the DTG checkpoint without guidance. A 32-frame generation length is selected with `--tf 32` (environment variable `REWIND_TF`).

### Table 2 generation metrics

```
python scripts/eval_generation.py --gen diff --seed 42 --k 20          # all 8,628 test windows, 20 samples each
python scripts/eval_generation.py --gen vbd_joint --seed 42 --k 20
```

Every generator, DTG included, is evaluated on the full set of test windows. Results are written to `results/eval/{gen}_s{seed}/eval.json`.

### Recommendation (Section 4.3)

```
python scripts/train_tfgn.py --arch tfgn --seed 42                       # the risk model used for scoring
python scripts/recommend.py --gen diff --gen-seed 42 --fights all \
    --tfgn-ckpt results/tfgn/ckpt_tfgn_s42.pt --shard 0 --nshard 4       # the 1,871 test fights, S = 1,024 candidates, chunks of 64
python scripts/recommend.py --gen diff --gen-seed 42 --summarize
```

`--fights all` (the default) runs the 1,871 test fights of the paper. `--fights aligned944` and `--fights recovered` restrict the run to its two parts, the 944 fights whose generation window lies inside a stored encounter segment and the 905 fights rebuilt around the first death. The selection rule of the paper run is the default (`--rule paper`); `--rule eq12 --w 1 --eta1 0 --eta2 0 --eps 0` selects by the Utility Score of Eq. 12 with its guard terms, and `--presets aggressive,neutral,defensive` adds the weight presets of Table 3. Output rows (one per fight) hold the baseline and candidate risks, ΔR_ally, ΔR_opp, the Utility Score, the selected candidate and the team-scale (Form) fields; `--summarize` aggregates them with match-clustered bootstrap intervals, separately for all 1,871 fights and for the two parts, and with the team-scale-only restriction.

### Human evaluation

See `human_eval/README.md` for the six tasks, the stimulus format, the offline demo (`python human_eval/demo/serve.py`) and the study guide (`human_eval/guide.pdf`).

## Repository layout

```
rewind/        package: config, io, tfgn/, dtg/, generators/, eval/, recommend/
scripts/       command-line entry points
notebooks/     00_setup … 07_human_eval (drivers around the package; outputs cleared)
tests/         pytest suite (CPU)
assets/        champion vocabulary and static attributes, walkable-terrain mask
human_eval/    tasks, figures, demo, guide, analysis
```

## Third-party material

Champion attributes and the champion vocabulary are game constants. The human-evaluation demo loads the minimap image and champion portraits from Riot's Data Dragon at run time; no game-client-derived 3D asset is redistributed (see `human_eval/README.md`).

## Data collection and Riot's third-party-application policy

The match records behind this repository were produced by instrumenting the *League of Legends* game client while it **played back replays of finished matches** (the "replay-client instrumentation" of the paper). The recorder read the per-frame game state (positions, health, resources, cooldowns, levels, deaths of the ten players) from the replay client's memory. It is read-only, runs only on replays after the match has ended, never runs during a live game, shows nothing to any player and takes no action in any game, and does not modify the client. Reading game state from a replay is not an issue under Riot's published policies, for the following reasons.

- **The Third-Party Applications policy concerns live play.** Riot's support article [*Third Party Applications*](https://support.riotgames.com/en-us/riot/events/third-party-applications) (February 10, 2025) states the principle "No software should compromise game integrity or negatively impact the in-game player experience, from the moment you press 'Play' until you log off", and prohibits applications that give a measurable player advantage: exposing information that is intentionally obfuscated, taking actions on your behalf, drawing conclusions for you during gameplay, or altering your field of intelligence. A replay of a finished match involves none of these: no player is in the game, a replay exposes the full state of both teams to every viewer by design, and nothing reaches a live game. The same article lists stat tracking as an acceptable use of third-party applications.
- **Reading game memory was explicitly permitted at the time of recording.** Riot's support article [*Game Memory Access Removed for Third Party Apps*](https://support.riotgames.com/en-us/riot/performance/game-memory-access-removed-for-third-party-apps) (September 29, 2026) states that Riot has allowed third-party applications "to read from or write to game memory for extracurricular use cases, including things like trackers, overlays, or mods", and announces that from October 6, 2026 game memory access is prevented by default for unknown third-party applications, with a grace period until April 2027 for approved tools, which must then use the official APIs. All recordings used here were made before this change, under the policy that permitted memory reading; the recorder is not and has never been a cheat, bot or overlay.
- **Going forward, the same data is available through official interfaces.** Riot provides the [Replay API](https://developer.riotgames.com/docs/lol) (playback control of a replay in the client) and the Live Client Data API, which exposes the game state of all players during replay playback. The recorder can be rebuilt on these interfaces without reading memory; the method does not depend on how the per-frame state was obtained.
- **Replay access.** In October 2026 (patches 26.20–26.21) Riot also restricted downloading replays of matches one did not play in and third-party replay downloads. The recordings predate this change, and this repository contains no replay files, no raw client data and no derived tensors.

*League of Legends* and its assets remain Riot Games' property.
