"""Draw docs/images/validation-loss.png from docs/data/validation-loss.csv (needs matplotlib)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOCS = Path(__file__).resolve().parents[1] / "docs"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = (("web", "Web pages", "#257de0"), ("math", "Maths", "#f47230"), ("textbooks", "Textbooks", "#00b894"),
          ("code", "Code", "#f2a600"))
FIRST_STEP, ANNEAL_STEP, LAST_STEP = 1_000, 55_000, 65_000


def main() -> None:
    with (DOCS / "data" / "validation-loss.csv").open(encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if int(row["step"]) >= FIRST_STEP]
    steps = [int(row["step"]) for row in rows]
    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor="white")
    for key, label, color in SERIES:
        values = [float(row[key]) for row in rows]
        ax.plot(steps, values, color=color, linewidth=2, solid_capstyle="round")
        ax.plot(steps[-1], values[-1], "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax.text(LAST_STEP + 1_100, values[-1], f"{label}  {values[-1]:.2f}", color=INK, va="center", fontsize=10.5)
    ax.axvline(ANNEAL_STEP, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(ANNEAL_STEP - 700, 3.72, "from step 55,000: longer texts,\nlearning rate falls to zero", color=MUTED, ha="right",
            va="top", fontsize=9.5)
    ax.set(xlim=(0, LAST_STEP), ylim=(0.8, 3.8))
    ax.set_xticks(range(0, LAST_STEP + 1, 10_000), [f"{s:,}" for s in range(0, LAST_STEP + 1, 10_000)])
    ax.set_xlabel("Training step", color=MUTED)
    ax.set_ylabel("Validation loss (lower is better)", color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[:].set_visible(False)
    fig.suptitle("Nova kept improving on text it had never seen", x=0.06, ha="left", color=INK, fontsize=14, weight="bold")
    fig.subplots_adjust(left=0.08, right=0.83, top=0.9, bottom=0.12)
    fig.savefig(DOCS / "images" / "validation-loss.png", dpi=130)


if __name__ == "__main__":
    main()
