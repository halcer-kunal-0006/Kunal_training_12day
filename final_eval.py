"""Score the baseline and the config chosen on validation (docs/analysis.md) on the test set, once."""
import json
import numpy as np
from src.experiment import BASE, evaluate_on_test

SEEDS = [0, 1, 2]
CONFIGS = {"baseline (lr 0.1)": BASE, "chosen (lr 0.5)": dict(BASE, lr=0.5)}

if __name__ == "__main__":
    out = {}
    for name, cfg in CONFIGS.items():
        runs = [evaluate_on_test(cfg, s) for s in SEEDS]
        out[name] = dict(cfg=cfg, per_seed=runs)
        for m in ("loss", "accuracy", "precision", "recall", "f1"):
            v = [r[m] for r in runs]
            out[name][m] = dict(mean=float(np.mean(v)), std=float(np.std(v)))
        print(f"{name:20s} " + " | ".join(f"{m} {out[name][m]['mean']:.4f}±{out[name][m]['std']:.4f}"
              for m in ("loss", "accuracy", "precision", "recall")))
        print("   confusion per seed [[TN,FP],[FN,TP]]:", [r["confusion"] for r in runs])
    json.dump(out, open("results/final_test.json", "w"), indent=2)
