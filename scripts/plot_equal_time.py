"""Plot OKLS against the Muon baseline at equal wall-clock time from the public W&B runs.

    pip install wandb matplotlib numpy
    python scripts/plot_equal_time.py docs/okls-equal-time     # writes .png and .pdf

Each OKLS run gets the baseline's steps divided by its step-time ratio, so both runs of a panel take the same
wall-clock time. The x-axis is the fraction of each run's own steps; the gap compares the two runs at the same
fraction. Train loss is smoothed by a centred moving average whose window is cut at the ends to the steps that exist.
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wandb

PROJECT = "marin-community/belay-wn"
PANELS = [
    ("Speedrun budget (3,030 Muon steps)",
     "bs-r14007-d512-softcap-tld-hlw-speedrun-m1-r1-i2-82843-tair-ff58",
     "bs-r14365-d512-softcap-tld-hlw-speedrun-m1-r1-i2-8284-1207143153"),
    ("10,767-step budget",
     "bs-r14006-d512-softcap-tld-hlw-d512-m1-r1-i2-82843-tair-a220b6c3-copy",
     "bs-r14373-d512-softcap-tld-hlw-d512-m1-r1-i2-82843-ta-1207154253"),
]
GRAY, BLUE = "#5F6368", "#1F77B4"


def fetch(api, run_id):
    run = api.run(f"{PROJECT}/{run_id}")
    rows = {int(r["_step"]): r["train/loss"] for r in run.scan_history(keys=["_step", "train/loss"], page_size=10000)}
    steps = np.array(sorted(rows))
    return steps, np.array([rows[s] for s in steps]), run.summary["eval/paloma/macro_loss"]


def smooth(y, w):
    k = np.ones(w)
    return np.convolve(y, k, mode="same") / np.convolve(np.ones_like(y), k, mode="same")


def main(out):
    api = wandb.Api(timeout=90)
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 12, "axes.labelsize": 11, "xtick.labelsize": 8.5,
                         "ytick.labelsize": 8.5, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.8), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    for col, (title, ctl, okls) in enumerate(PANELS):
        s0, y0, p0 = fetch(api, ctl)
        s1, y1, p1 = fetch(api, okls)
        f0, f1 = s0 / s0[-1], s1 / s1[-1]
        w = max(25, len(s0) // 50)
        ax = axes[0, col]
        ax.plot(f0, smooth(y0, w), color=GRAY, lw=1.6, label=f"Muon, {s0[-1] + 1:,} steps: Paloma {p0:.4f}")
        ax.plot(f1, smooth(y1, w), color=BLUE, lw=1.6,
                label=f"OKLS, {s1[-1] + 1:,} steps: Paloma {p1:.4f} ({p1 - p0:+.4f})")
        tail = np.concatenate([smooth(y0, w)[f0 > 0.08], smooth(y1, w)[f1 > 0.08]])
        lo, hi = tail.min(), tail.max()
        ax.set_ylim(lo - 0.03, hi + 0.45 * (hi - lo))
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("train loss")
        ax.legend(loc="upper right", fontsize=8, facecolor="white", edgecolor="none", framealpha=1)

        gap = y1 - np.interp(f1, f0, y0)  # baseline read at OKLS's fractions of the budget
        ax = axes[1, col]
        ax.axhline(0, color="black", lw=0.8)
        ax.plot(f1, smooth(gap, 3 * w), color=BLUE, lw=1.6)
        ax.set_ylabel("train-loss gap\n(OKLS − Muon)")
        ax.set_xlabel("fraction of the wall-clock budget")
        ax.set_xlim(0, 1)
        last = gap[f1 >= 0.8]
        blocks = np.array([b.mean() for b in np.array_split(last, 10)])
        print(f"{title}: Paloma Δ {p1 - p0:+.4f}; train-loss gap over the last 20% "
              f"{last.mean():+.4f} ± {blocks.std(ddof=1) / np.sqrt(len(blocks)):.4f}")
    for ax in axes.flat:
        ax.grid(True, ls="--", lw=0.8, color="#B0B0B0", alpha=0.7)
    fig.tight_layout()
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=220)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "okls-equal-time")
