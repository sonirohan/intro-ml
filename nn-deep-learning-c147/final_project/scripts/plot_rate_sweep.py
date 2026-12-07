"""Plot test CER vs. sampling rate for each model, for the writeup.

Reads logs/runs/summary.csv (written by scripts/summarize.py) and saves
writeup/figures/cer_vs_rate.pdf.

Usage (from the final_project folder):
    python scripts/plot_rate_sweep.py
"""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SUMMARY = os.path.join("logs", "runs", "summary.csv")
OUT = os.path.join("writeup", "figures", "cer_vs_rate.pdf")

# Fixed per-model styling: color, marker, and line style all differ so the
# two series are distinguishable in grayscale and for colorblind readers.
STYLE = {
    "gru_ctc": dict(label="GRU", color="#257de0", marker="o", linestyle="-"),
    "tds_conv_ctc": dict(label="TDS (baseline)", color="#f47230", marker="s",
                         linestyle="--"),
}


def main():
    data = {}
    with open(SUMMARY, newline="") as f:
        for row in csv.DictReader(f):
            try:
                rate, cer = int(row["rate_hz"]), float(row["test_cer"])
            except (KeyError, ValueError):
                continue
            data.setdefault(row["model"], []).append((rate, cer))

    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for model, style in STYLE.items():
        points = sorted(data.get(model, []))
        if not points:
            continue
        rates, cers = zip(*points)
        ax.plot(rates, cers, linewidth=1.5, markersize=5, **style)

    ax.set_xscale("log", base=2)
    rates = sorted({r for pts in data.values() for r, _ in pts})
    ax.set_xticks(rates)
    ax.set_xticklabels([str(r) for r in rates])
    ax.minorticks_off()
    ax.set_xlabel("Sampling rate (Hz)")
    ax.set_ylabel("Test CER (%)")
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT)
    fig.savefig(OUT.replace(".pdf", ".png"), dpi=200)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
