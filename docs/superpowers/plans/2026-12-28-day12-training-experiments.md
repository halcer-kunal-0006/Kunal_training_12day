# Day 12 Training Experiments Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run a small, controlled experiment matrix (learning rate, batch size, optimizer, weight decay) on the Day 11 NumPy ANN, save every curve and metric, and write a README that says what worked, what didn't and what is still uncertain.

**Architecture:** Reuse the Day 11 code (`data.py`, `ann.py`, `diagnose.py`) unchanged. Add a small `optim.py` (SGD, momentum, Adam), extend `fit` with an `optimizer` and `weight_decay` argument, and add `experiment.py`, which runs one config for one seed and returns a result dict. A driver script runs each experiment over 3 seeds and writes JSON, CSV and PNG files into `results/`.

**Tech Stack:** Python 3.14, NumPy 2.5.5, scikit-learn 1.10.0, matplotlib 3.11.2, pytest 9.2.0 (same pins as Day 11, managed with `uv`).

**Spec:** the Day 12 brief (Tasks A-D and acceptance criteria). Day 11 project: `/home/hp/Documents/day 11`.

## Global Constraints

- Change **one factor at a time**. Every other setting stays at the Day 11 baseline: sizes `[30,16,8,1]`, SGD, lr `0.1`, batch `32`, max epochs `300`, patience `20`, split seed `42`.
- Hypotheses are written to `docs/hypotheses.md` and committed **before** any experiment runs.
- Every run uses seeds `[0, 1, 2]` for init and shuffling. The data split stays at seed 42, so seeds measure training noise, not split noise.
- Choosing a setting uses **validation** metrics only. The test set is evaluated once, for the final chosen config, in the last task.
- Save for every run: config, seed, per-epoch train/val loss and accuracy, best epoch, epochs run, wall-clock seconds, final train/val metrics, `diverged` flag.
- Diverged runs are recorded, never crashed on, and never silently dropped from tables.
- No dropout implementation (YAGNI). Weight decay is the only regulariser tested. README states this.
- Results must be real output. No numbers in the README that were not printed by a run.

## Review Focus

- A diverged run (lr `5.0`) must produce a result row with `diverged=True`, not an exception that kills the whole grid.
- Same seed + same config run twice gives identical curves (comparability).
- Different configs with the same seed start from the same initial weights (fair comparison).
- Batch size larger than the training set (full-batch) must work and give 1 update per epoch.
- Momentum with `beta=0` must equal plain SGD; Adam's first step must be bias-corrected (about `lr` in size).
- Weight decay must shrink weights but leave biases alone.
- `summarize` with a diverged seed in the group must not average NaNs into a "good" mean.

---

## File Structure

```
src/data.py, ann.py, diagnose.py   copied from Day 11, unchanged
src/optim.py                       NEW  SGD / Momentum / Adam: step(params, grads)
src/train.py                       MODIFIED  fit(..., optimizer, weight_decay), returns history incl. seconds
src/experiment.py                  NEW  run_one, run_grid, summarize
run_experiments.py                 NEW  driver: all grids -> results/
tests/test_optim.py                NEW
tests/test_train.py                copied from Day 11 + new cases
tests/test_experiment.py           NEW
docs/hypotheses.md                 NEW  written before running
results/                           NEW  <grid>.json, summary.csv, <grid>_curves.png, run_info.json
README.md                          NEW  humanised, same voice as Day 11
```

---

### Task 1: Project setup and Day 11 baseline

**Files:**
- Create: `/home/hp/day 12/{src,tests}/` by copying from Day 11: `src/{__init__,data,ann,diagnose,train}.py`, `tests/{conftest,test_ann,test_data,test_diagnose,test_train}.py`, `requirements.txt`, `.gitignore`
- Create: `.venv`, git repo

**Interfaces:**
- Produces: a working copy of Day 11 whose 28 tests pass in the new folder.

- [ ] **Step 1: Copy files** with `cp -r` for the paths above (not `.venv`, `results/`, `.git`).
- [ ] **Step 2: Build env:** `uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt`
- [ ] **Step 3: Run** `.venv/bin/pytest -q`. Expected: `28 passed`.
- [ ] **Step 4: Init git and commit:** `git init`, add `results/` and `__pycache__/` handling to `.gitignore` only if not already there (keep `results/` tracked, since saved output is a deliverable). Commit message: `Start Day 12 from the Day 11 ANN baseline`.

---

### Task 2: Hypotheses (Task A, written before any run)

**Files:**
- Create: `docs/hypotheses.md`

**Interfaces:**
- Produces: the predictions that Task 8 compares against. Each hypothesis has: factor, values, prediction, what would prove it wrong.

- [ ] **Step 1: Write `docs/hypotheses.md`** with the two primary factors and two secondary ones, in plain language:
  - **H1 learning rate** (SGD, batch 32): values `0.001, 0.01, 0.1, 0.5, 5.0`. Prediction: `0.001` is still underfitting at 300 epochs (val loss clearly above baseline, no early stop); `0.01` to `0.5` end up within noise of each other on val accuracy; `5.0` diverges or oscillates. Wrong if `0.001` matches baseline val loss, or `5.0` trains fine.
  - **H2 batch size** (SGD, lr 0.1): values `8, 32, 128, 341 (full batch)`. Prediction: smaller batch = noisier validation curve and more updates per epoch, so fewer epochs to the best val loss but more seconds per epoch; full batch is smoothest but slowest to converge per epoch. Wrong if full batch reaches the best epoch in fewer epochs than batch 8.
  - **H3 optimizer** (batch 32): SGD lr 0.1, momentum 0.9 lr 0.01, Adam lr 0.001. Prediction: Adam and momentum reach their best val loss in fewer epochs than plain SGD; final val accuracy is similar. Wrong if SGD is clearly faster.
  - **H4 weight decay** (SGD, patience 20): `0, 1e-3, 1e-2`. Prediction: small decay narrows the train/val loss gap; with early stopping already on, the val metric gain is within noise. Wrong if the gap does not shrink.
  - Include a "what I'd count as a real difference" rule: a difference counts only if the gap in mean val loss is larger than the spread (std) across the 3 seeds.
- [ ] **Step 2: Commit:** `Write Day 12 hypotheses before running experiments`.

---

### Task 3: Optimizers

**Files:**
- Create: `src/optim.py`
- Test: `tests/test_optim.py`

**Interfaces:**
- Produces: `make_optimizer(name: str, lr: float, **kw) -> Optimizer` where `name` in `{"sgd","momentum","adam"}`; every optimizer has `step(params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None` that updates `params` in place. `momentum` takes `beta=0.9`; `adam` takes `beta1=0.9, beta2=0.999, eps=1e-8`. Unknown name raises `ValueError`.

- [ ] **Step 1: Write failing tests** in `tests/test_optim.py`:
  - `test_sgd_step`: params `{"W": [1.0]}`, grad `[0.5]`, lr `0.1` -> `0.95`.
  - `test_momentum_zero_beta_equals_sgd`: 5 steps of random grads give identical params for `momentum(beta=0)` and `sgd`.
  - `test_momentum_accumulates`: two steps with the same grad `g`, lr 1, beta 0.9 move by `g` then `1.9*g` (total `2.9*g`).
  - `test_adam_first_step_is_about_lr`: grad `[123.0]`, lr `0.001` -> param changes by `0.001` within 1e-6 (bias correction; size is independent of gradient scale).
  - `test_unknown_optimizer_raises`: `make_optimizer("rmsprop", 0.1)` raises `ValueError`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_optim.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `src/optim.py` with classes `SGD`, `Momentum`, `Adam` and `make_optimizer`. Momentum uses `v = beta*v + g; p -= lr*v`. Adam keeps per-key `m`, `v` and a step counter, with bias correction.
- [ ] **Step 4: Run tests.** Expected: 5 passed.
- [ ] **Step 5: Commit:** `Add SGD, momentum and Adam optimizers with tests`.

---

### Task 4: Extend `fit` (optimizer, weight decay, timing)

**Files:**
- Modify: `src/train.py`
- Test: `tests/test_train.py` (add cases, keep the Day 11 ones passing)

**Interfaces:**
- Consumes: `make_optimizer` from Task 3.
- Produces: `fit(model, data, lr=0.1, batch_size=32, epochs=200, patience=15, seed=42, optimizer="sgd", weight_decay=0.0, **opt_kw) -> dict` with the old history keys plus `seconds: float` and `updates_per_epoch: int`. Defaults reproduce Day 11 behaviour exactly. Weight decay adds `weight_decay * W` to each `W*` gradient (weights only, not `b*`).

- [ ] **Step 1: Write failing tests** in `tests/test_train.py`:
  - `test_default_fit_matches_day11`: `fit` with defaults on the real data gives `best_epoch == 94` for the Day 11 settings (`epochs=300, patience=20`). This pins backward compatibility.
  - `test_weight_decay_shrinks_weights`: same seed, `weight_decay=0.1` gives a smaller sum of squared weights than `0`.
  - `test_weight_decay_leaves_biases_out`: with a zero-gradient stub, biases are unchanged after a step while weights shrink. (If a stub is awkward, assert via a unit helper `_add_decay(grads, params, wd)` that `b*` grads are unchanged.)
  - `test_full_batch_one_update_per_epoch`: `batch_size=10_000` gives `updates_per_epoch == 1`.
  - `test_history_has_seconds`: `h["seconds"] > 0`.
- [ ] **Step 2: Run.** Expected: new tests FAIL, old ones pass.
- [ ] **Step 3: Modify `fit`** to build the optimizer once, call `opt.step(model.params, grads)` instead of the inline update, add decay to the gradients before stepping, time the loop with `time.perf_counter`, and set `updates_per_epoch = ceil(n / batch_size)`.
- [ ] **Step 4: Run** `.venv/bin/pytest -q`. Expected: all pass (28 old + new).
- [ ] **Step 5: Commit:** `Let fit take an optimizer and weight decay, record runtime`.

---

### Task 5: Experiment runner

**Files:**
- Create: `src/experiment.py`
- Test: `tests/test_experiment.py`

**Interfaces:**
- Consumes: `load_split`, `ANN`, `bce`, `fit`, `metrics`.
- Produces:
  - `BASE = dict(optimizer="sgd", lr=0.1, batch_size=32, weight_decay=0.0, epochs=300, patience=20)`
  - `run_one(cfg: dict, seed: int) -> dict` with keys `cfg, seed, diverged, best_epoch, epochs_run, seconds, updates_per_epoch, train_loss, val_loss, train_acc, val_acc` (per-epoch lists) and `final` = `{"train": {...}, "val": {...}}` metrics at the best weights. When `fit` raises `RuntimeError`, return `diverged=True`, empty `final`, and whatever history exists is not needed (empty lists).
  - `run_grid(factor: str, values: list, seeds: list[int], base: dict = BASE) -> list[dict]` (one `run_one` per value x seed, only `factor` changed from `base`; `optimizer` grids may pass dicts of overrides, see Task 6).
  - `summarize(rows: list[dict]) -> list[dict]` grouped by config: `n_diverged`, mean and std over **non-diverged** seeds of `val_loss_min`, `val_acc`, `best_epoch`, `seconds`, and `gap = train_acc - val_acc` at best epoch. A group where all seeds diverged reports `None` values, not NaN.

- [ ] **Step 1: Write failing tests** in `tests/test_experiment.py`:
  - `test_run_one_is_deterministic`: two calls, same cfg and seed -> identical `val_loss` lists.
  - `test_same_seed_same_init_across_configs`: `ANN` built for seed 1 has identical `W1` regardless of cfg (assert through a helper `make_model(seed)` that `run_one` uses).
  - `test_diverged_run_is_recorded`: cfg with `lr=1e6` returns `diverged is True`, no exception.
  - `test_run_grid_changes_only_one_factor`: every row's cfg equals `BASE` except the swept key.
  - `test_summarize_ignores_diverged_seeds`: rows with one diverged seed give `n_diverged == 1` and a finite mean from the other seeds.
  - `test_summarize_all_diverged_gives_none`: all-diverged group -> `val_acc_mean is None`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** `src/experiment.py`. `make_model(seed)` builds `ANN([30,16,8,1], seed=seed)`. Load the split once per process (split seed 42) and reuse. Use `statistics.mean/pstdev` or NumPy.
- [ ] **Step 4: Run tests.** Expected: pass.
- [ ] **Step 5: Commit:** `Add experiment runner with seed handling and divergence recording`.

---

### Task 6: Driver, saved results and curves (Task B)

**Files:**
- Create: `run_experiments.py`
- Output: `results/{lr,batch,optimizer,weight_decay}.json`, `results/summary.csv`, `results/{lr,batch,optimizer,weight_decay}_curves.png`, `results/run_info.json`, `results/log.txt`

**Interfaces:**
- Consumes: `run_grid`, `summarize`, `BASE`.
- Produces: files above. `summary.csv` columns: `grid, config, n_diverged, val_loss_min_mean, val_loss_min_std, val_acc_mean, val_acc_std, best_epoch_mean, seconds_mean, gap_mean`.

- [ ] **Step 1: Implement the driver.** Grids and seeds `[0,1,2]`:
  - `lr`: `[0.001, 0.01, 0.1, 0.5, 5.0]`
  - `batch_size`: `[8, 32, 128, 341]`
  - `optimizer`: three override dicts `{optimizer:"sgd", lr:0.1}`, `{optimizer:"momentum", lr:0.01}`, `{optimizer:"adam", lr:0.001}`
  - `weight_decay`: `[0.0, 1e-3, 1e-2]`
  Each grid writes its JSON (all rows, full curves). The baseline cell (`lr 0.1, batch 32, sgd, wd 0`) is run once per grid, not shared, to keep the files independent. Write `run_info.json` (seeds, grids, Python/NumPy/sklearn versions, platform, total seconds) and a `log.txt` line per run.
- [ ] **Step 2: Plots.** For each grid one PNG with two panels: validation loss vs epoch (mean line over seeds, one colour per value) and train-minus-val accuracy or train vs val loss for the seed 0 run. Label axes, mark best epoch with a dashed line, skip diverged runs in the plot but list them in the title (`lr=5.0: diverged 3/3`).
- [ ] **Step 3: Run** `.venv/bin/python run_experiments.py`. Expected: finishes in a few minutes, prints the summary table. If a grid takes over 10 minutes, cut max epochs to 200 and note it in the README.
- [ ] **Step 4: Check determinism:** run twice, `diff results/summary.csv` between runs (copy the first to the scratchpad). Expected: identical except `seconds_*` columns. Note this in the README rather than hiding it.
- [ ] **Step 5: Commit** code and results: `Run the Day 12 experiment matrix and save curves and metrics`.

---

### Task 7: Compare curves (Task C)

**Files:**
- Create: `docs/analysis.md` (working notes, becomes README source)

**Interfaces:**
- Consumes: `results/summary.csv`, the PNGs, `docs/hypotheses.md`.

- [ ] **Step 1: Read the PNGs** and `summary.csv`. For each hypothesis write one row: prediction, what happened (with numbers), verdict (`held`, `failed`, `unclear`), using the "gap larger than seed spread" rule from Task 2.
- [ ] **Step 2: Interpret each curve carefully.** For every grid, say whether runs look underfit (both losses high and still falling), overfit (train falls, val rises) or fine. Say which differences are inside seed noise and call them unclear.
- [ ] **Step 3: Pick the final config** by mean validation loss, with ties broken by shorter runtime. Record the choice and why.
- [ ] **Step 4: Commit:** `Compare experiment curves against the hypotheses`.

---

### Task 8: Final test evaluation of the chosen config

**Files:**
- Create: `final_eval.py`
- Output: `results/final_test.json`

**Interfaces:**
- Consumes: the chosen config from Task 7 and `BASE`.

- [ ] **Step 1: Write `final_eval.py`:** train baseline and chosen config on seeds `0,1,2`, evaluate **test** metrics once per run, save mean/std to `results/final_test.json`. It must not be rerun after tuning anything.
- [ ] **Step 2: Run it** and print the table. Expected: the chosen config's test accuracy is within about 2 points of baseline. If the chosen config is not clearly better, say so.
- [ ] **Step 3: Commit:** `Evaluate baseline and chosen config on the test set once`.

---

### Task 9: Humanised README (Task D)

**Files:**
- Create: `README.md`

**Voice rules (match Day 11):** first person, plain words, short sentences, explain a term the first time it appears, say what I didn't check, no marketing words, no "robust/leverage/comprehensive", no filler summary paragraphs. Use `no-ai-slop` skill on the draft before committing. Every number copied from `results/`.

**Sections, in this order:**
1. **Title + 3-line intro:** what I ran, on which model, headline finding in one honest sentence.
2. **Quick start:** `uv venv` / `pytest -q` / `run_experiments.py` / `final_eval.py`, with the real test count and runtime.
3. **What I wanted to find out:** the four hypotheses in one short table (factor, values, my prediction), noting they were written before running.
4. **How I kept it fair:** one factor at a time, 3 seeds, same split, same init per seed, validation for choosing, test touched once.
5. **The optimizers in my own words:** SGD, momentum, Adam, 2-3 sentences each, plus the update formula.
6. **Results:** one table per grid from `summary.csv` (mean ± std), the curve PNG embedded under each, then 2-4 bullets "Reading the curves" with underfit/overfit/noise called out carefully.
7. **Did my predictions hold?** table: prediction / outcome / verdict (`held`, `failed`, `unclear`).
8. **Final test numbers:** baseline vs chosen, from `final_test.json`.
9. **What worked, what didn't, what's uncertain:** three short lists.
10. **Edge cases I handled (each has a test):** table like Day 11 (diverged run recorded, full batch, momentum beta 0, Adam bias correction, weight decay skips biases, summarize with diverged seeds).
11. **Reproducibility:** seeds, pinned versions, `run_info.json`, and honestly: curves identical across reruns, `seconds` are not.
12. **Limitations:** 3 seeds only, one split, one dataset, 114 test rows, no dropout or augmentation tried, tiny model where runtime differences are small, no learning-rate schedule, grids are one-at-a-time so interactions (e.g. Adam with batch 8) are untested.
13. **Project layout.**
14. **Viva cheat-sheet in my own words:** lr too high; how early stopping works; why larger batch changes optimisation; why one run isn't enough. Answers must come from what the experiments showed (cite the numbers).
15. **Daily report** (all 8 fields from the brief; the bug/challenge must be a real one hit during the build, with root cause; tomorrow's plan).

- [ ] **Step 1: Draft** the README from `docs/analysis.md` and `results/`.
- [ ] **Step 2: Run the `no-ai-slop` skill** on the draft, keep the first-person voice and the numbers unchanged.
- [ ] **Step 3: Verify** every number in the README against `results/*.json` and `summary.csv` (grep or eyeball a few of each table), and `pytest -q` count matches the Quick start.
- [ ] **Step 4: Commit:** `Add Day 12 README with experiment results and report`.

---

## Self-Review

- **Spec coverage:** hypotheses (T2), single-factor runs with saved config/results (T5-6), curve comparison incl. runtime (T6-7), report of worked/failed/uncertain (T9), reproducibility via seeds, pins, run_info (T5-6), viva answers and daily report (T9), tests and logs included.
- **Type consistency:** `make_optimizer`/`step` (T3) used by `fit` (T4); `fit` history keys used by `run_one` (T5); `summarize` keys used for `summary.csv` (T6).
- **Time (about 8h):** T1 15m, T2 30m, T3 30m, T4 30m, T5 45m, T6 60m + run time, T7 45m, T8 15m, T9 60m, plus study time.
- **Known risk:** if `fit`'s Day 11 `best_epoch == 94` check differs after copying (different NumPy build), update the expected value from the Day 11 run on this machine rather than the test.
