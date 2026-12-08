"""Plot final loss against step time for the full training runs (3,030 steps, seed 408, 8 x H100).

    pip install matplotlib
    python scripts/plot_speed_loss.py docs/okls-speed-loss     # writes .png and .pdf

The numbers are the README's "Full training runs" table. Loss is the final Paloma macro loss; step time is the
whole training step relative to Muon (0.1928 s).
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GRAY, BLUE, ORANGE = "#5F6368", "#1F77B4", "#FF7F0E"

# (label, step time vs Muon, final loss, label offset in points)
RUNS = [
    ("Muon", 1.000, 3.0227, (8, -3)),
    ("OKLS, original defaults, bf16x3", 1.142, 3.0193, (-8, 8)),
    ("OKLS, stable, bf16x3", 1.131, 3.0027, (8, -10)),
    ("OKLS, stable, TF32, 7-step roots", 1.097, 3.0058, (8, 4)),
    ("+ roots every 2nd update", 1.058, 3.0035, (4, 11)),
    ("+ 6-step roots", 1.050, 3.0035, (4, -11)),
    ("OKLS, recommended", 1.037, 3.0034, (-8, -11)),
]


def main(out):
    plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    muon_loss = RUNS[0][2]
    ax.axhline(muon_loss, color=GRAY, lw=0.9, ls="--", zorder=1)
    for label, x, y, (dx, dy) in RUNS:
        color = GRAY if label == "Muon" else ORANGE if "recommended" in label else BLUE
        ax.scatter([x], [y], s=60, color=color, edgecolor="white", linewidth=0.8, zorder=3)
        ha = "left" if dx > 0 else "right"
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=8.5,
                    color="black")
    ax.set_xlabel("step time vs Muon (lower is faster)")
    ax.set_ylabel("final held-out loss (lower is better)")
    ax.set_xlim(0.95, 1.21)
    ax.set_ylim(2.998, 3.026)
    ax.grid(True, ls="--", lw=0.8, color="#B0B0B0", alpha=0.7)
    fig.tight_layout()
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=220)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "okls-speed-loss")
