# Day 12: what actually changes when I change how the network trains

Day 11 gave me a network that works. This project asks a different question: which of my training settings matter, and how would I know? I changed the learning rate, batch size, optimizer and weight decay one at a time on the same NumPy network, ran each setting with 3 seeds, and saved every curve.

Batch size and learning rate change how fast training gets there, and a learning rate that is too small or too big breaks it. Nothing else I tried beat the Day 11 settings by more than the noise between seeds. On the test set the baseline scores 97.4% and my "chosen" setting 97.7%, and that gap is smaller than the seed-to-seed spread.

## Quick start

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/pytest -q                  # 64 tests, all pass (28 from Day 11, 36 new)
.venv/bin/python run_experiments.py  # all four experiments, ~7 seconds, writes results/
.venv/bin/python final_eval.py       # scores baseline vs chosen on the test set, once
```

### Test run and output

![pytest -v: 64 passed](results/screenshots/pytest.png)

![run_experiments.py summary](results/screenshots/run_experiments.png)

![final_eval.py test numbers](results/screenshots/final_eval.png)

These images are rendered from the saved text output (`results/*_output.txt`) by `make_screenshots.py`, not captured from a live terminal. The text files hold the same output.

## What I wanted to find out

I wrote these predictions in `docs/hypotheses.md` and committed them **before** running anything, so I couldn't bend them to fit the results.

| Factor | Values | My prediction |
|---|---|---|
| Learning rate | 0.001, 0.01, 0.1, 0.5, 5.0 | 0.001 underfits, 0.01 to 0.5 are close, 5.0 is unstable |
| Batch size | 8, 32, 128, 341 (all rows) | smaller batch gets to its best epoch sooner but costs more per epoch; full batch is the smoothest |
| Optimizer | SGD, momentum, Adam | momentum and Adam get to their best epoch sooner than SGD |
| Weight decay | 0, 0.001, 0.01 | more decay shrinks the train/validation gap; the validation gain is within noise |

## How I kept it fair

- **One factor at a time.** Everything else stays at the Day 11 baseline: SGD, learning rate 0.1, batch 32, 300 epochs max, patience 20.
- **3 seeds per setting** (0, 1, 2). The seed changes the starting weights and the batch order. The train/validation/test split is fixed (seed 42), so differences come from training, not from which rows landed where.
- **Same seed, same starting weights** in every setting, so setting A and setting B begin from the same network.
- **A difference only counts if it's bigger than the std across seeds.** Otherwise I call it unclear.
- **Validation picks, test judges.** I chose the final setting from validation numbers and wrote the rule down (`docs/analysis.md`) before looking at the test set. The test set was only scored by `final_eval.py` (see Limitations).

## The three optimizers, in my own words

All three turn a gradient `g` into a weight change.

- **SGD:** `w = w - lr * g`. Step straight downhill.
- **Momentum:** `v = beta * v + g; w = w - lr * v`. Keep part of the last direction, like a ball rolling. It smooths out zig-zags, and with `beta = 0` it is plain SGD (there's a test for that).
- **Adam:** keeps a running average of the gradient (`m`) and of its square (`v`), then steps by `lr * m / sqrt(v)`. Weights with large gradients take smaller steps. `m` and `v` start at 0, so the first averages are too small; Adam divides by `1 - beta^t` to fix that. A test checks that the very first step is about `lr` in size whatever the gradient's scale.

Weight decay adds `wd * w` to each weight's gradient, which pulls weights toward 0. I skip biases, because shrinking them doesn't reduce overfitting in the same way.

## Results (real output from `run_experiments.py`)

Numbers are mean over 3 seeds, with the std in brackets where it matters. "Best epoch" is where validation loss was lowest. 114 validation rows means one row is 0.9 accuracy points.

### Learning rate (`results/lr_curves.png`)

| lr | val loss (best) | val acc | best epoch | epochs run | flags |
|---|---|---|---|---|---|
| 0.001 | 0.195 (±0.107) | 0.962 | 299 | 300 | never stopped, still falling |
| 0.01 | 0.053 (±0.013) | 0.971 | 299 | 300 | never stopped, still falling |
| **0.1 (baseline)** | 0.036 (±0.005) | 0.985 | 80 | 101 | |
| 0.5 | 0.033 (±0.0001) | 0.982 | 18 | 39 | |
| 5.0 | 0.431 (±0.215) | 0.737 | 7 | 28 | 1 unstable, 2 collapsed |

![learning rate curves](results/lr_curves.png)

- **0.001 and 0.01 are underfitting.** Train and validation loss are both still dropping when the 300-epoch budget runs out. More epochs would help; regularisation would not.
- **0.5 is not worse than 0.1.** It gets there in about 40% of the epochs. The curve is bumpier.
- **5.0 is broken, and early stopping can hide it.** Seed 0 scored 0.982 on validation, but only because epoch 0 happened to be good (loss 0.13) and early stopping restored it. After that the loss jumped to about 0.98. Seeds 1 and 2 ended near 0.60 and 0.63 accuracy, close to always guessing "benign" (63% of rows). If I had run one seed I could have thought lr 5.0 was fine.

### Batch size (`results/batch_curves.png`)

| batch | val loss (best) | val acc | best epoch | ms per epoch |
|---|---|---|---|---|
| 8 | 0.031 (±0.006) | 0.985 | 19 | 2.06 |
| **32 (baseline)** | 0.036 (±0.005) | 0.985 | 80 | 0.71 |
| 128 | 0.039 (±0.007) | 0.980 | 240 | 0.35 |
| 341 (full) | 0.053 (±0.014) | 0.977 | 299 | 0.25 |

![batch size curves](results/batch_curves.png)

- **Smaller batch means more weight updates per epoch** (43 for batch 8, 11 for batch 32, 3 for batch 128, 1 for full batch), so it gets there in fewer epochs. That's the clearest result of the day. Each epoch costs more, so total time ends up about the same (0.085 s for batch 8, 0.077 s for full batch); epochs are the fairer comparison.
- **Full batch hits the epoch limit still improving**, so it's budget-limited like the small learning rates.
- **I predicted batch 8 would be noisiest and full batch smoothest. The numbers don't back that up** (average epoch-to-epoch change in validation loss: 0.0074, 0.0070, 0.0112, 0.0121 for batch 8, 32, 128, full). In the plot, batch 8 looks a little jumpier to the eye, but I didn't measure that beyond the number above.

### Optimizer (`results/optimizer_curves.png`)

| setting | val loss (best) | val acc | best epoch | ms per epoch |
|---|---|---|---|---|
| SGD, lr 0.1 | 0.036 (±0.005) | 0.985 | 80 | 0.71 |
| momentum 0.9, lr 0.01 | 0.037 (±0.005) | 0.980 | 92 | 0.79 |
| Adam, lr 0.001 | 0.041 (±0.015) | 0.982 | 112 | 1.19 |

My prediction failed: plain SGD reached its best epoch first. But each optimizer got **one** learning rate that I picked by habit, not by tuning, so the result only holds at these settings. Adam also costs about 1.7x more per epoch.

### Weight decay (`results/weight_decay_curves.png`)

| decay | val loss (best) | val acc | train minus val accuracy | best epoch |
|---|---|---|---|---|
| **0 (baseline)** | 0.036 (±0.005) | 0.985 | 0.008 | 80 |
| 0.001 | 0.031 (±0.005) | 0.982 | 0.015 | 127 |
| 0.01 | 0.036 (±0.002) | 0.988 | 0.003 | 111 |

The train/validation gap does not shrink steadily (0.008, 0.015, 0.003), and every gap here is under one validation row. The validation-loss gain from 0.001 is 0.004, and the seed std is 0.005. That is no evidence either way. Early stopping was already limiting overfitting.

## Did my predictions hold?

| Prediction | Verdict |
|---|---|
| lr 0.001 underfits | held |
| lr 0.01 to 0.5 are close | partly failed: 0.01 is clearly behind (val acc 0.971 vs 0.985), though it's still improving at epoch 299 |
| lr 5.0 unstable | held |
| small batch reaches its best epoch sooner, costs more per epoch | held |
| full batch is smoothest | failed |
| momentum and Adam are faster than SGD | failed (at these settings) |
| optimizers end at similar accuracy | held |
| decay shrinks the train/val gap | failed or unclear |
| decay's validation gain is within noise | held |

## Final test numbers

The selection rule, fixed before the test set was touched: take the setting with the lowest mean validation loss (batch 8), then among everything within one std of it, pick the cheapest. That is **lr 0.5**.

| | test loss | test accuracy | precision | recall |
|---|---|---|---|---|
| Baseline (lr 0.1) | 0.088 (±0.010) | 0.974 (±0.007) | 0.977 | 0.981 |
| Chosen (lr 0.5) | 0.090 (±0.013) | 0.977 (±0.004) | 0.977 | 0.986 |

These are the same within noise. The chosen setting matches the baseline in about 40% of the epochs; it isn't more accurate. (Day 11's single run scored 97.4% too, which matches the baseline's mean.)

## What worked, what didn't, what's still uncertain

**Worked**
- Smaller batches and a larger learning rate (up to 0.5) cut the epochs needed without hurting accuracy.
- Logging per-epoch curves for every seed. They exposed lr 5.0, which a restored best-epoch score would have hidden.

**Didn't**
- My predictions about batch-size noise, optimizer speed and weight decay's gap.
- lr 0.001 and 0.01 within 300 epochs.

**Still uncertain**
- Whether Adam or momentum would beat SGD with a tuned learning rate.
- Whether weight decay helps at all on this model. Early stopping may be doing the same job.
- Whether any of the small differences (0.031 vs 0.036 val loss) would survive 20 seeds instead of 3.

## Edge cases I handled (each has a test)

| Risk | What happens |
|---|---|
| Learning rate so big the ReLUs die | The weights stay finite and loss stalls near 10, so Day 11's "not finite" check never fires. Runs get a `collapsed` flag (best weights no better than guessing the majority class). Tested with lr 1e6. |
| Best epoch looks fine but later epochs blow up | Early stopping restores the best epoch. An `unstable` flag marks runs where validation loss later rises above 3x the best. Tested with lr 5.0. |
| NaN weights | `fit` raises, `run_one` catches it, records `diverged=True`, and the grid carries on. Tested by forcing the error. |
| Healthy run with a high first-epoch loss | Must not be called unstable. Only epochs after the best one count (see the bug below). |
| Full batch (batch bigger than the data) | One update per epoch; tested. |
| Partial last batch | 200 rows with batch 32 gives 7 updates (6 full, 1 partial); tested. |
| Momentum with beta 0 | Equals plain SGD; tested. |
| Adam's first step | About `lr` whatever the gradient scale, and a zero gradient doesn't produce NaN; tested. |
| Weight decay on biases | Skipped; tested. |
| Unknown optimizer or factor name | `ValueError` / `KeyError`, not a silent default. |
| Diverged seed inside a group | Counted in `n_diverged`, left out of means. All seeds diverged gives blank cells, not NaN. |
| Old behaviour changed by the new `fit` | A test pins Day 11's result (best epoch 94). |

## Reproducibility

- Seeds 0, 1, 2 for init and batch order, split seed 42, versions pinned in `requirements.txt`, environment in `results/run_info.json`.
- I ran `run_experiments.py` twice and `summary.csv` matched in every column except `seconds_mean`. Training curves are identical; wall-clock time is not.
- Timing is tiny (0.02 to 0.22 s per run), so the seconds column is noisy. Epoch counts are the safer comparison.

## Limitations

- **3 seeds.** I can see big effects (batch 8 vs full batch, lr 0.001 vs 0.1). I can't resolve differences of a few thousandths in loss.
- **The test set was scored twice.** I ran `final_eval.py` once to get the numbers and once more to save its output. The output was identical and I changed no setting in between, but it's not strictly "once".
- **One dataset, one split, 114 validation rows and 114 test rows.** One row is 0.9 points of accuracy.
- **One-at-a-time grids.** I never tested interactions, such as Adam with batch 8 or a large learning rate with weight decay.
- **Optimizer comparison is not tuned.** Each got one learning rate.
- **No dropout, data augmentation or learning-rate schedule.** Dropout is more code than this experiment needs, and augmentation doesn't suit 30 numeric columns.
- **The 300-epoch budget cut off the slow settings** (lr 0.001, 0.01, full batch). Their results are "after 300 epochs", not "at convergence".
- **The `unstable` threshold (3x) and `collapsed` rule are my own heuristics**, chosen after seeing lr 5.0.

## Project layout

```
src/optim.py        SGD, momentum, Adam
src/train.py        training loop with optimizer, weight decay, early stopping (Day 11 + changes)
src/experiment.py   run one config for one seed, run a grid, summarise over seeds
run_experiments.py  runs the four grids, writes results/
final_eval.py       baseline vs chosen on the test set
make_screenshots.py renders saved output text into results/screenshots/*.png
docs/               hypotheses.md (written first), analysis.md, implementation plan
results/            per-run JSON with full curves, summary.csv, *_curves.png, log.txt, run_info.json, final_test.json
tests/              64 tests
```

## Viva cheat-sheet (answers in my own words)

**What happens if the learning rate is too high?** The steps overshoot the minimum and the loss bounces or climbs. In my runs, lr 5.0 jumped from 0.13 to about 0.98 after one epoch, and two of three seeds ended near majority-class guessing. In this ReLU network the weights didn't become NaN; the neurons died and the output went constant.

**How does early stopping work?** Track validation loss each epoch and keep a copy of the weights from the best one. If it hasn't improved for `patience` epochs (20 here), stop and restore that copy. It stops training at the point where memorising starts. It also hides what happens after the best epoch, which is why I flagged instability separately.

**Why might a larger batch change optimisation behaviour?** A bigger batch means fewer weight updates per epoch (1 for full batch, 43 for batch 8). Each gradient is less noisy, but you make fewer of them. In my runs batch 8 reached its best epoch around epoch 19 and the full batch never reached it within 300.

**Why is one run not always enough to claim a result?** Seeds change the starting weights and batch order, and the results move. At lr 5.0 seed 0 scored 0.982 on validation and seeds 1 and 2 scored about 0.60 and 0.63. The seed std was also as large as the gap between several settings.

## Daily report

**Topics learned:** Epochs, batch size and shuffling, and how each one changes training. SGD, momentum and Adam, and how sensitive training is to the learning rate. Weight decay and early stopping. Using seeds and saved run records so results can be compared.

**What I can explain without notes:** What a too-high learning rate does, how early stopping works, why batch size changes the number of updates, and why one run isn't enough. The answers are in the viva section above, with numbers from my own runs.

**Implementation completed:** Three optimizers, a training loop that takes an optimizer and weight decay, a runner that does one config for one seed, a driver for four experiments with 3 seeds each, and a final test evaluation. 64 tests, saved curves and logs, and this README.

**Tests/experiment results:** 64 tests pass. Batch size had the clearest effect: batch 8 reached its best epoch around epoch 19 and full batch never did. Learning rates of 0.001 and 0.01 were still underfitting at 300 epochs, and 5.0 broke. Optimizer and weight decay made no difference beyond seed noise. Test accuracy was 97.4% for the baseline and 97.7% for lr 0.5, which is the same within noise.

**One bug or challenge and its root cause:** My `unstable` flag fired on almost every run, including the baseline. The cause was that I compared the highest validation loss over all epochs with the best one, and epoch 0 is always much higher than the best because that's where learning starts. I fixed it by only looking at epochs after the best one, and I wrote a failing test for it first. I also expected lr 1e6 to trigger the "diverged" error. It didn't, because the ReLUs died and the weights stayed finite, so I added a separate `collapsed` flag.

**One design decision and why:** I wrote the hypotheses and the rule for picking the final setting before running anything and before touching the test set. That way I couldn't adjust them to match the results. Several of my predictions turned out wrong, and I reported them as wrong.

**Blocker and what I tried:** Nothing stopped me. The closest thing was that no setting clearly beat the baseline. I checked whether the gaps were bigger than the seed spread, they weren't, so I reported "same quality, fewer epochs" and didn't pick a winner.

**Tomorrow's plan:** Tune each optimizer's learning rate properly, run 10 or more seeds on the close calls, try dropout, and compare against logistic regression.
