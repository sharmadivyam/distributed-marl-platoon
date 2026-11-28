# New ideas on top of NeurComm

Everything for the new ideas lives in this folder, so a failed idea can be deleted without
touching the existing results. In `mpi/platoon_mpi.py` the ideas only add options that are off by
default. `mpi/check_mpi.py` still gives exactly the same numbers, and the existing demo runs
re-record frame for frame.

| Idea | Folder | Status |
|---|---|---|
| 2. Predict late messages instead of reusing them | `predict/` | done: helps NeurComm under delay (modest), see below |
| 3. Robust NeurComm (trained with late or lost messages) | `robust/` | mixed: much better under faults, but crashes when the leader brakes hard |
| 1. Safety shield | `shield/` | after 3 |

## Watching the new lanes next to the old ones

```bash
python ideas/make_extra_lanes.py          # records the new lanes into ideas/logs/sections/
python -m simulator.server --port 8767 --sections mpi/demo_sections.json --extra ideas/demo_extra.json
```

The new lanes are labelled "NEW (idea N)" and appear under the old lanes in the matching sections.
Leave out `--extra` and you get the old page exactly.

## Idea 2: prediction

When a message is late, the car used to reuse the old one (`--fallback last`) or estimate only the
front car's speed from its radar (`--fallback radar`). Radar can't estimate the rest of a NeurComm
message: the neighbour's observation, last policy and LSTM hidden state.

New fallbacks:
- `--fallback predict`: the beacon also carries the sender's acceleration, and the receiver moves
  the old values forward by the message's age. Speed = speed + accel × age, and the gap the same
  way (physics only, no training).
- `--predictor ideas/predict/model/predictor.pt` (NeurComm): a small network predicts the whole
  73-number message now from the old message, the car's own observation now and then, and the
  age. It was trained on 200 clean NeurComm drives (`predict/train_predictor.py`).
- `--fallback radar_predict`: the front car's speed comes from radar and the rest from prediction.

```bash
python ideas/predict/train_predictor.py   # ~5 min
python ideas/predict/sweep.py             # 10 seeds, delay and loss sweeps -> ideas/results/predict_sweep.csv
```

### Results (10 seeds, NeurComm avg reward per step; no faults = -75.8)

| Delay | Reuse last (old) | Radar (old) | Physics guess | Radar + learned prediction |
|---|---|---|---|---|
| 0.1 s | -82.2 | -80.4 | -76.8 | -78.9 |
| 0.3 s | -98.9 | -82.4 | -80.1 | -79.1 |
| 0.5 s | -112.1 | -82.8 | -87.4 | **-79.1** |
| 1.0 s | -199.7 (1 crash) | -83.2 | -162.7 (1 crash) | **-78.7** |

- Radar + learned prediction beats the best old fallback (radar) on 10/10 seeds at 0.3 s, 7/10 at
  0.5 s and 8/10 at 1 s. It removes about half of what radar still loses, and it stays flat up to 1 s.
- The physics guess alone is not enough: it's fine for short delays and breaks down at 1 s.
- With 50% of messages lost, every fallback is within 2 points of each other, so it's no real gain there.
- IA2C: radar already recovers almost everything, so prediction adds nothing.
- Cost: one extra float (4 bytes) per beacon. The predictor only runs when a message is late, so
  fault-free driving is unchanged.

Graph: `results/predict_delay.png`, numbers: `results/predict_sweep.csv`.

## Idea 3: robust NeurComm

`robust/robust_nc.py` puts the MPI faults into training: late or lost messages, with the "last
value" fallback, for both the NeurComm messages and the beacon that the car's own observation and
OVM controller use. Under delay it gives the same actions and rewards as the MPI runs, step for
step. With faults off it is identical to normal NeurComm.

What we tried (`robust/train_robust.py`, picks by `robust/pick_checkpoint.py` on validation seeds
90000+, tested by `robust/evaluate.py` on the report's test seeds):
1. Training from scratch with faults (3 seeds): no good. Training is unstable, one seed collapsed
   to "do nothing" like normal NeurComm does.
2. Fine-tuning our best NeurComm (seed 13) with faults at the normal learning rate: every update
   wrecks the policy. The control run without faults did the same.
3. **Fine-tuning at a 10x smaller learning rate (5e-5), 30k steps:** this worked. All 3 robust runs
   found a better checkpoint on validation; the 3 control runs (same, without faults) never did.

Test seeds (avg reward per step, closer to 0 is better, (n) = crashed test seeds):

| Model | No faults (50 seeds) | 0.3 s delay | 0.5 s delay | 1 s delay | 50% lost |
|---|---|---|---|---|---|
| Normal NeurComm (start) | -94.3 | -98.9 | -112.1 | -305.4 (1) | -81.8 |
| Robust s21 | -87.0 | -52.6 | -82.3 | -321.4 (1) | -56.1 |
| Robust s22 | -63.4 | -55.1 | -67.9 | -179.9 | -54.2 |
| Robust s23 (best on validation, shown in the demo) | -71.1 (1) | -55.1 | -63.3 | -135.9 | -50.6 |

**But: leader brakes hard at 30 s (MPI, 5 seeds):** normal NeurComm 0/5 crashes, robust s21 5/5,
s22 5/5, s23 4/5. Our training never has a hard brake, and the fine-tuned policy has not learned to
handle one (not yet checked why). That is a safety regression, so idea 3 is not
usable as is. Fix to try: add random leader brakes to the fault training, or put the safety shield
(idea 1) on top.

Numbers: `results/robust_eval.csv`.
