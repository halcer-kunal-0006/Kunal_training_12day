"""Run every experiment grid over several seeds and write curves, metrics and a summary into results/."""
import csv, json, platform, sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
from src.experiment import BASE, run_grid, summarize

SEEDS = [0, 1, 2]
GRIDS = {  # name -> (factor, values). One factor changes per grid; everything else stays at BASE.
    "lr": ("lr", [0.001, 0.01, 0.1, 0.5, 5.0]),
    "batch": ("batch_size", [8, 32, 128, 341]),  # 341 = every training row = full batch
    "optimizer": ("optimizer", [dict(optimizer="sgd", lr=0.1), dict(optimizer="momentum", lr=0.01),
                                dict(optimizer="adam", lr=0.001)]),
    "weight_decay": ("weight_decay", [0.0, 1e-3, 1e-2]),
}
COLS = ["grid", "config", "n_runs", "n_diverged", "n_unstable", "n_collapsed", "val_loss_min_mean",
        "val_loss_min_std", "val_acc_mean", "val_acc_std", "best_epoch_mean", "epochs_run_mean",
        "seconds_mean", "gap_mean"]


def write_summary(path, summaries):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for grid, rows in summaries.items():
            for s in rows:
                w.writerow([grid, s["label"]] + ["" if s[c] is None else s[c] for c in COLS[2:]])


def plot_grid(path, name, rows):
    labels = list(dict.fromkeys(r["label"] for r in rows))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(labels)))
    fig = plt.figure(figsize=(3.2 * len(labels), 7))
    gs = fig.add_gridspec(2, len(labels))
    top = fig.add_subplot(gs[0, :])
    for lab, c in zip(labels, colors):
        rs = [r for r in rows if r["label"] == lab]
        for i, r in enumerate(rs):
            if r["val_loss"]:
                top.plot(r["val_loss"], color=c, alpha=1.0 if i == 0 else 0.35, lw=1.5 if i == 0 else 1,
                         label=lab if i == 0 else None)
        bad = sum(r["diverged"] for r in rs)
        if bad:
            top.plot([], [], color=c, ls=":", label=f"{lab} (diverged {bad}/{len(rs)})")
    top.set_yscale("log"); top.set_xlabel("epoch"); top.set_ylabel("validation loss (log)")
    top.set_title(f"{name}: validation loss, all 3 seeds (seed 0 bold)"); top.legend(fontsize=8)
    for j, lab in enumerate(labels):
        ax = fig.add_subplot(gs[1, j])
        r = next(r for r in rows if r["label"] == lab and r["seed"] == SEEDS[0] and r["val_loss"]) \
            if any(r["label"] == lab and r["val_loss"] for r in rows) else None
        if r is None:
            ax.set_title(f"{lab}\n(diverged)", fontsize=8); continue
        ax.plot(r["train_loss"], "--", label="train"); ax.plot(r["val_loss"], label="validation")
        ax.axvline(r["best_epoch"], ls=":", c="gray"); ax.set_yscale("log")
        ax.set_title(lab + (" [unstable]" if r["unstable"] else "") + (" [collapsed]" if r["collapsed"] else ""),
                     fontsize=8)
        ax.set_xlabel("epoch"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def run_all(out, seeds=SEEDS, grids=GRIDS, base=BASE):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    t0, log, summaries = time.perf_counter(), [], {}
    for name, (factor, values) in grids.items():
        rows = run_grid(factor, values, seeds, base=base)
        for r in rows:
            f = r["final"].get("val", {})
            log.append(f"{name:12s} {r['label']:32s} seed {r['seed']} | epochs {r['epochs_run']:3d} best {r['best_epoch']} | "
                       f"val acc {f.get('accuracy', float('nan')):.3f} | {r['seconds'] or 0:.2f}s"
                       f"{' | DIVERGED' if r['diverged'] else ''}{' | unstable' if r['unstable'] else ''}"
                       f"{' | collapsed' if r['collapsed'] else ''}")
        (out / f"{name}.json").write_text(json.dumps(rows))
        plot_grid(out / f"{name}_curves.png", name, rows)
        summaries[name] = summarize(rows)
    (out / "log.txt").write_text("\n".join(log) + "\n")
    write_summary(out / "summary.csv", summaries)
    (out / "run_info.json").write_text(json.dumps(dict(
        seeds=list(seeds), base=base, grids={k: v[1] for k, v in grids.items()},
        python=sys.version.split()[0], numpy=np.__version__, sklearn=sklearn.__version__,
        platform=platform.platform(), total_seconds=round(time.perf_counter() - t0, 1)), indent=2))
    return summaries


if __name__ == "__main__":
    for name, rows in run_all("results").items():
        print(f"\n== {name} ==")
        for s in rows:
            f = lambda v, d=4: "  n/a " if v is None else f"{v:.{d}f}"
            print(f"{s['label']:34s} div {s['n_diverged']} unst {s['n_unstable']} coll {s['n_collapsed']} | "
                  f"val loss {f(s['val_loss_min_mean'])}±{f(s['val_loss_min_std'])} | val acc {f(s['val_acc_mean'], 3)} | "
                  f"best ep {f(s['best_epoch_mean'], 1)} | gap {f(s['gap_mean'], 3)} | {f(s['seconds_mean'], 2)}s")
