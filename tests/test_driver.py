import csv, json
import run_experiments as rx
from src.experiment import BASE


def test_run_all_writes_every_artifact(tmp_path):
    base = dict(BASE, epochs=4, patience=4)
    grids = {"lr": ("lr", [0.01, 0.1]), "batch": ("batch_size", [32, 100_000])}
    rx.run_all(tmp_path, seeds=[0, 1], grids=grids, base=base)
    for name in ("lr", "batch"):
        rows = json.loads((tmp_path / f"{name}.json").read_text())
        assert len(rows) == 4 and "val_loss" in rows[0]  # full curves are saved
        assert (tmp_path / f"{name}_curves.png").stat().st_size > 0
    table = list(csv.DictReader((tmp_path / "summary.csv").open()))
    assert [r["grid"] for r in table] == ["lr", "lr", "batch", "batch"]
    assert {"config", "n_diverged", "n_unstable", "n_collapsed", "val_loss_min_mean", "val_acc_mean",
            "best_epoch_mean", "seconds_mean", "gap_mean"} <= set(table[0])
    info = json.loads((tmp_path / "run_info.json").read_text())
    assert info["seeds"] == [0, 1] and "numpy" in info and "python" in info
    assert (tmp_path / "log.txt").read_text().count("\n") == 8  # one line per run


def test_summary_csv_writes_blank_for_all_diverged(tmp_path):
    rx.write_summary(tmp_path / "s.csv", {"g": [dict(label="x", n_runs=2, n_diverged=2, n_unstable=0, n_collapsed=0,
        val_loss_min_mean=None, val_loss_min_std=None, val_acc_mean=None, val_acc_std=None,
        best_epoch_mean=None, epochs_run_mean=None, seconds_mean=None, gap_mean=None)]})
    row = next(csv.DictReader((tmp_path / "s.csv").open()))
    assert row["val_acc_mean"] == "" and row["n_diverged"] == "2"
