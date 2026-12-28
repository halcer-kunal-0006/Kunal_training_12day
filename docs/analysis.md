# Day 12 analysis (validation data only; test set not touched yet)

Numbers come from `results/summary.csv` and `results/*.json`. 3 seeds per cell. The validation set has
114 rows, so **one row is 0.88 accuracy points**; accuracy gaps under about 1 point are noise.
Rule from `hypotheses.md`: a difference counts only if it is bigger than the seed std.

## Did the predictions hold?

| H | Prediction | What happened | Verdict |
|---|---|---|---|
| H1 | lr 0.001 still underfits | val loss 0.195 vs 0.036 baseline (gap 0.16 > std 0.107); all 3 seeds hit epoch 299 with loss still falling | **held** |
| H1 | lr 0.01 to 0.5 close on val accuracy | 0.971 / 0.985 / 0.982. lr 0.01 is lower (0.971 vs 0.985, std 0.004) and also never early-stopped (best epoch 299): budget-limited. 0.1 and 0.5 agree. | **partly failed** |
| H1 | lr 5.0 unstable | all 3 seeds flagged: seeds 1 and 2 collapsed (val acc 0.596, 0.632, near the 63% majority rate); seed 0 jumped from 0.13 to ~0.98 after epoch 0 | **held** |
| H2 | smaller batch reaches best val loss in fewer epochs, but each epoch costs more | best epoch 19 / 80 / 240 / 299 for batch 8 / 32 / 128 / full; ms per epoch 2.06 / 0.71 / 0.35 / 0.25 | **held** |
| H2 | full batch smoothest | mean epoch-to-epoch change in val loss (first 40 epochs): 0.0074 / 0.0070 / 0.0112 / 0.0121. Batch 8 is not noisier than 32 and full batch is not smoother. | **failed** |
| H3 | momentum and Adam reach best epoch sooner than SGD | best epoch 80 (SGD), 92 (momentum), 112 (Adam) | **failed** (SGD at lr 0.1 was fastest) |
| H3 | similar final val accuracy | 0.985 / 0.980 / 0.982, all within 1 row | **held** |
| H4 | more decay narrows the train/val accuracy gap | gap 0.008 / 0.015 / 0.003 for decay 0 / 1e-3 / 1e-2: not monotonic, and all under 1 row | **failed / unclear** |
| H4 | val gain within seed noise | val loss 0.0357 / 0.0313 / 0.0357; best minus baseline is 0.0044, std is 0.0047 | **held** |

## Reading the curves

- **Underfit:** lr 0.001, lr 0.01 and full batch. Train and validation loss both still fall at the epoch budget and
  train loss is not far below validation loss. They need more epochs or more updates, not more regularisation.
- **Mild overfit:** the baseline and lr 0.5. Train loss keeps dropping while validation loss flattens, then the best epoch
  is restored. The gap is small (train loss 0.02 vs val loss 0.04).
- **Unstable:** lr 5.0. Early stopping restored epoch 0 on seed 0, which scores 0.982 on validation by luck. Looking
  only at the restored model would have hidden this; the other two seeds show the real behaviour.
- **Collapse is not divergence.** At huge learning rates the ReLU units die (all outputs 0), the output becomes a
  constant, gradients vanish and the weights stay finite. The Day 11 "weights are not finite" check never fires.
  Loss sits at 10.18 for lr 1e6.
- **Optimizer settings are not matched.** SGD lr 0.1, momentum lr 0.01 and Adam lr 0.001 each got one guess,
  not a tuned rate. "SGD is faster" means "at these settings".
- **Runtime:** runs take 0.02 to 0.22 s, so differences between cells are mostly epoch count. Per epoch,
  smaller batches cost more because there are more updates. Adam costs about 1.7x per epoch (1.19 vs 0.71 ms).

## Selection rule (fixed before the test set was used)

Take the cell with the lowest mean val loss (batch 8, 0.0309 ± 0.0063). Among cells whose mean val loss is within one
std of it (<= 0.0372), pick the one with the smallest mean total runtime.
That is **lr = 0.5** (0.0334, 0.028 s, 39 epochs on average). None of the cells beats the baseline by more than seed
noise, so the choice is "same quality, a third of the epochs", not "better".
