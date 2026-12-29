"""Redraw Figures 3 to 6 of the paper from results/ as vector PDF. Needs matplotlib.

    python paper/make_figures.py --out paper/figures

The plotting code used for the manuscript was not kept, so the layout differs and some values differ by 0.01 (rounding). Figure 3
shows every evaluation of the 300M run; the manuscript shows a selection. Figures 1 and 2 are diagrams and contain no results.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--results", type=Path, default=ROOT / "results")
ap.add_argument("--out", type=Path, default=ROOT / "paper/figures")
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

D = ["ctg", "syl", "hbj", "sdp", "bsl"]
NAMES = ["Chittagong", "Sylhet", "Habiganj", "Sandwip", "Barishal"]
BLUE, ORANGE, GREEN, RED, GREY = "#2a78d6", "#eb6834", "#1b9e77", "#b3262a", "#5f5e5a"
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8a8984",
        "axes.labelcolor": "black",
        "xtick.color": GREY,
        "ytick.color": GREY,
        "pdf.fonttype": 42,
    }
)


def load(name):
    return json.loads((args.results / name).read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(args.out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(args.out / f"{name}.pdf")


def figure3():
    curve = lambda run: np.array(load(f"training_runs/curve_{run}.json")["valid"]["Unit Error Rate (UER)"], dtype=float)
    big, small, matched = curve("matched_pool_1b"), curve("pool_15k"), curve("matched_pool")
    small = small[small[:, 0] <= 5000]
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.plot(*small.T, "--s", color=ORANGE, ms=3.5, lw=1.5, label="300M, Ben-10 data")
    ax.plot(*big.T, "-o", color=BLUE, ms=3.5, lw=1.5, label="1B, data-matched")
    ax.axhline(matched[:, 1].min(), color=GREEN, ls=":", lw=1.5, label="300M, data-matched, after 20,000 steps")
    for c, dy in ((small, 5), (big, 5)):
        ax.annotate(f"{c[-1, 1]:.2f}", c[-1], (3, dy), textcoords="offset points", color=GREY)
    ax.set(xlabel="Training steps (from the base model)", ylabel="Development CER (%)", xlim=(0, 5600), ylim=(30, 44))
    ax.grid(axis="y", color="#e6e5e0", lw=0.6)
    ax.legend(frameon=False, fontsize=7)
    save(fig, "figure_3_dev_curve")


def figure4():
    rows = {
        (r["model"], r["eval"]): r["cer"] for r in load("matched_1b_cer/cross_dialect.json") if r["split"] == "test"
    }
    change = np.array([[rows[(f"ss_{a}", b)] - rows[("pool5_15k", b)] for b in D] for a in D])
    fig, ax = plt.subplots(figsize=(3.8, 2.9))
    cmap = LinearSegmentedColormap.from_list("change", ["#1c5cab", "#86b6ef", "#f0efec", "#ee9a9a", RED])
    im = ax.imshow(change, cmap=cmap, vmin=-6, vmax=6)
    for (i, j), v in np.ndenumerate(change):
        ax.text(
            j,
            i,
            f"{v:+.2f}",
            ha="center",
            va="center",
            fontsize=7,
            weight="bold" if i == j else "normal",
            color="white" if abs(v) > 4.5 else "black",
        )
    ax.set_xticks(range(5), NAMES, rotation=25, ha="right")
    ax.set_yticks(range(5), [f"{n} residual" for n in NAMES])
    ax.set_xlabel("Test region")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.9).set_label("CER change against the shared adapter (points)", fontsize=7)
    save(fig, "figure_4_cross_dialect")


def figure5():
    mixed = load("mixed_traffic/mixed_traffic.json")
    curves, base = mixed["mix_curve_cer"], mixed["results"]["base"]
    share = np.array(sorted(map(float, curves["ours_routed"])))
    ours, shared = (np.array([curves[k][f"{s:.1f}"] for s in share]) for k in ("ours_routed", "pool5_15k"))
    fig, (top, low) = plt.subplots(2, 1, figsize=(3.5, 3.6), sharex=True, height_ratios=[2, 1])
    # the share is counted in reference characters, so every curve is a straight line between its two end points
    top.plot(
        [0, 100],
        [base["dialect"]["cer"], base["standard"]["cer"]],
        "--",
        color="#8a8984",
        lw=1.3,
        label="Base model, no adaptation",
    )
    top.plot(100 * share, shared, "--s", color=ORANGE, ms=3, lw=1.5, label="Shared adapter")
    top.plot(100 * share, ours, "-o", color=BLUE, ms=3, lw=1.5, label="Ours, variety gate")
    top.set_ylabel("CER (%)")
    top.legend(frameon=False, fontsize=7)
    low.plot(100 * share, ours - shared, "-o", color=BLUE, ms=3, lw=1.5)
    low.fill_between(100 * share, ours - shared, 0, color=BLUE, alpha=0.15, lw=0)
    low.axhline(0, color=GREY, lw=0.8)
    low.set(xlabel="Share of standard Bangla (% of reference characters)", ylabel="Difference\n(points)")
    for ax in (top, low):
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
    save(fig, "figure_5_mixture")


def figure6():
    c = np.array(load("mixed_traffic/mixed_traffic.json")["gate_confusion_rows_true"]["matrix"])
    share = 100 * c / c.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.8, 3))
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=100)
    for (i, j), v in np.ndenumerate(c):
        if v:
            ax.text(j, i, v, ha="center", va="center", fontsize=7, color="white" if share[i, j] > 55 else "black")
    names = NAMES + ["Standard"]
    ax.set_xticks(range(6), names, rotation=30, ha="right")
    ax.set_yticks(range(6), names)
    ax.set(xlabel="Gate decision", ylabel="True variety")
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, shrink=0.9).set_label("Row share (%)", fontsize=7)
    save(fig, "figure_6_gate_confusion")


for draw in (figure3, figure4, figure5, figure6):
    draw()
