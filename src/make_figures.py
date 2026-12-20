"""Draw the learning curve and the policy comparison from outputs/."""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
SERIES = "#257de0"
RECESSIVE = "#d6d6d6"

LABELS = {"q_learning": "Q-learning", "random": "Random",
          "always_CIP": "Always CIP", "always_AK": "Always AK",
          "always_MEM": "Always MEM", "always_IMI": "Always IMI"}


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RECESSIVE)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=3, color=RECESSIVE)
    ax.xaxis.label.set_color(TEXT_SECONDARY)
    ax.yaxis.label.set_color(TEXT_SECONDARY)


def moving_average(x, w=100):
    return np.convolve(x, np.ones(w) / w, mode="valid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--fig_dir", default="figures")
    args = ap.parse_args()

    curves = np.load(os.path.join(args.out_dir, "learning_curves.npy"))
    with open(os.path.join(args.out_dir, "results.json")) as fh:
        summary = json.load(fh)["summary"]

    smoothed = np.array([moving_average(c) for c in curves])
    x = np.arange(smoothed.shape[1]) + 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)

    ax1.fill_between(x, smoothed.min(0), smoothed.max(0), color=SERIES, alpha=0.18,
                     linewidth=0)
    ax1.plot(x, smoothed.mean(0), color=SERIES, linewidth=2)
    ax1.set_xlabel("Training episode")
    ax1.set_ylabel("Episode reward (100-episode mean)")
    ax1.set_title("Learning curve", color=TEXT_PRIMARY, fontsize=11, loc="left", pad=10)
    ax1.grid(axis="y", color=RECESSIVE, linewidth=0.6, alpha=0.7)
    ax1.set_axisbelow(True)
    style(ax1)
    ax1.annotate(f"band = range over {len(curves)} seeds", xy=(0.97, 0.06),
                 xycoords="axes fraction", ha="right", fontsize=8.5,
                 color=TEXT_SECONDARY)

    order = sorted(summary.items(), key=lambda kv: kv[1]["mean_reward"])
    names = [LABELS.get(k, k) for k, _ in order]
    values = [v["mean_reward"] for _, v in order]
    errors = [v["std_across_seeds"] for _, v in order]
    colors = [SERIES if k == "q_learning" else RECESSIVE for k, _ in order]

    y = np.arange(len(names))
    ax2.barh(y, values, xerr=errors, color=colors, height=0.6,
             error_kw=dict(ecolor=TEXT_SECONDARY, lw=1, capsize=3))
    ax2.set_yticks(y, names, color=TEXT_PRIMARY)
    ax2.set_xlabel("Mean total reward over 50 evaluation episodes")
    ax2.set_title("Learned policy vs. fixed-drug and random baselines",
                  color=TEXT_PRIMARY, fontsize=11, loc="left", pad=10)
    ax2.grid(axis="x", color=RECESSIVE, linewidth=0.6, alpha=0.7)
    ax2.set_axisbelow(True)
    style(ax2)
    span = max(abs(v) for v in values)
    for yi, v, e in zip(y, values, errors):
        ax2.text(v - e - span * 0.035, yi, f"{v:.1f}", va="center", ha="right",
                 fontsize=9, color=TEXT_PRIMARY)
    ax2.set_xlim(min(v - e for v, e in zip(values, errors)) - span * 0.17, 0)

    fig.tight_layout()
    os.makedirs(args.fig_dir, exist_ok=True)
    path = os.path.join(args.fig_dir, "results.png")
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    print("wrote", path)


if __name__ == "__main__":
    main()
