"""Render saved terminal output (results/*_output.txt) as terminal-style PNGs. Not a live capture."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render(txt_path, png_path, prompt):
    lines = [prompt] + Path(txt_path).read_text().rstrip("\n").split("\n")
    w = max(len(l) for l in lines)
    fig = plt.figure(figsize=(max(6, w * 0.085 + 0.6), len(lines) * 0.19 + 0.5), facecolor="#1e1e1e")
    fig.text(0.01, 0.995, "\n".join(lines), family="monospace", fontsize=7.5, color="#d4d4d4", va="top", ha="left",
             linespacing=1.25)
    fig.savefig(png_path, dpi=130, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    out = Path("results/screenshots")
    render("results/pytest_output.txt", out / "pytest.png", "$ .venv/bin/pytest -v")
    render("results/run_experiments_output.txt", out / "run_experiments.png", "$ .venv/bin/python run_experiments.py")
    render("results/final_eval_output.txt", out / "final_eval.png", "$ .venv/bin/python final_eval.py")
