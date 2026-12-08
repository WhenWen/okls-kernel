"""Bar charts of the full training runs (3,030 steps, seed 408, 8 x H100): final loss and step time vs Muon.

    pip install matplotlib
    python scripts/plot_full_runs.py docs/okls-full-runs     # writes .png and .pdf

The numbers are the README's "Full training runs" table. Loss is the final Paloma macro loss. Step time is the
whole training step relative to Muon (0.1928 s).
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GRAY, LIGHT, DARK, BAND = "#9AA0A6", "#6FA8DC", "#1F77B4", "#FDE3CC"
NOISE = 0.003  # run-to-run difference of the final loss for one setting

# (label, final loss, step time vs Muon, recommended)
RUNS = [
    ("Muon", 3.0227, 1.000, False),
    ("OKLS, original defaults, bf16x3", 3.0193, 1.142, False),
    ("OKLS, stable, bf16x3", 3.0027, 1.131, False),
    ("OKLS, stable, TF32, 7-step roots", 3.0058, 1.097, False),
    ("  + roots every 2nd update", 3.0035, 1.058, False),
    ("  + 6-step roots instead of 7", 3.0035, 1.050, False),
    ("OKLS, recommended", 3.0034, 1.037, True),
]


def color(label, best):
    return GRAY if label == "Muon" else DARK if best else LIGHT


def main(out):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5, "pdf.fonttype": 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True, gridspec_kw={"width_ratios": [1, 1]})
    y = list(range(len(RUNS)))[::-1]
    labels = [r[0] for r in RUNS]
    muon_loss = RUNS[0][1]

    # left: final loss (axis zoomed to the values, as in the report)
    lo, hi = 2.995, 3.029
    a.axvspan(muon_loss - NOISE, muon_loss + NOISE, color=BAND, zorder=0, label=f"noise (±{NOISE})")
    for yi, (label, loss, _, best) in zip(y, RUNS):
        a.barh(yi, loss - lo, left=lo, height=0.62, color=color(label, best), zorder=2)
        a.text(loss + 0.0004, yi, f"{loss:.4f}", va="center", fontsize=9, zorder=4,
               bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    a.axvline(muon_loss, color="black", lw=1.8, zorder=3, label=f"Muon {muon_loss:.4f}")
    a.set_xlim(lo, hi)
    a.set_title("Final held-out loss", loc="left", fontweight="bold")
    a.set_xlabel("Paloma macro loss (lower is better)")
    a.legend(loc="lower right", fontsize=8.5, framealpha=1, edgecolor="#cccccc")

    # right: step time overhead
    for yi, (label, _, t, best) in zip(y, RUNS):
        pct = 100 * (t - 1)
        b.barh(yi, pct, height=0.62, color=color(label, best), zorder=2)
        b.text(pct + 0.3, yi, "reference" if label == "Muon" else f"+{pct:.1f}%", va="center", fontsize=9,
               color="#5F6368" if label == "Muon" else "black")
    b.set_xlim(0, 17)
    b.set_title("Step time vs Muon", loc="left", fontweight="bold")
    b.set_xlabel("extra time per training step (%; lower is faster)")

    a.set_yticks(y)
    a.set_yticklabels(labels)
    for ax in (a, b):
        ax.grid(True, axis="x", ls="--", lw=0.8, color="#B0B0B0", alpha=0.7, zorder=0)
        ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=220)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "okls-full-runs")
