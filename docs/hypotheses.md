# Day 12 hypotheses (written BEFORE running any experiment)

Baseline (Day 11): SGD, lr 0.1, batch 32, no weight decay, max 300 epochs, patience 20, split seed 42.
Each experiment changes **one** factor. Each cell runs with seeds 0, 1, 2.

**Rule for "a real difference":** a gap in mean validation loss counts only if it is bigger than the
spread (std) across the 3 seeds. Anything smaller is "unclear", not a win.

## H1: learning rate (SGD, batch 32): 0.001, 0.01, 0.1, 0.5, 5.0
- **Prediction:** 0.001 is still underfitting after 300 epochs (validation loss clearly above the
  baseline's, no early stop). 0.01 to 0.5 end up close on validation accuracy. 5.0 is unstable:
  the loss jumps around or the weights blow up.
- **Wrong if:** 0.001 reaches the baseline's validation loss, or 5.0 trains as smoothly as 0.1.

## H2: batch size (SGD, lr 0.1): 8, 32, 128, 341 (full batch)
- **Prediction:** a smaller batch gives more updates per epoch, so it reaches its best validation
  loss in fewer epochs, but each epoch takes longer and the curve is noisier. Full batch (1 update
  per epoch) gives the smoothest curve and needs the most epochs.
- **Wrong if:** full batch reaches its best epoch in fewer epochs than batch 8.

## H3: optimizer (batch 32): SGD lr 0.1, momentum 0.9 lr 0.01, Adam lr 0.001
- **Prediction:** momentum and Adam reach their best validation loss in fewer epochs than plain SGD.
  Final validation accuracy is about the same for all three.
- **Wrong if:** plain SGD reaches its best epoch first.

## H4: weight decay (SGD, lr 0.1, batch 32): 0, 1e-3, 1e-2
- **Prediction:** more decay narrows the gap between train and validation accuracy (less
  memorising). Early stopping is already on, so the validation gain is probably within seed noise.
- **Wrong if:** the train/validation gap does not shrink as decay grows.
