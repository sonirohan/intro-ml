#!/usr/bin/env python3
"""Collect the results of every run under logs/runs/ into one comparison.

Writes, to logs/runs/:
  summary.csv        one row per run, machine-readable
  summary.md         the same table in markdown (for the write-up)
  cer_comparison.png bar chart of best train, best val, and test CER per run
  (loss curves are written by plot_loss.py: loss_comparison.png and <run>/loss.png)

Per-run values come from:
  results.json   final test metrics and trainable parameter count (written by train.py)
  metrics.csv    per-epoch train/CER and val/CER (Lightning CSV logger)
  time, status   written by scripts/run_common.sh

"Best" CER is the lowest value over all epochs. Test CER is the final test
evaluation of the best checkpoint.

Usage (from the final_project folder):
  python scripts/summarize.py
"""

import csv
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUNS_DIR = os.path.join("logs", "runs")
COLUMNS = [
    "model", "rate_hz", "best_train_cer", "best_val_cer", "test_cer",
    "trainable_params", "train_time_s", "status",
]


def read_text(path, default="n/a"):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def read_metrics(run_dir):
    paths = sorted(glob.glob(os.path.join(run_dir, "**", "metrics.csv"), recursive=True))
    if not paths:
        return []
    with open(paths[-1], newline="") as f:
        return list(csv.DictReader(f))


def best_value(rows, key):
    values = [float(r[key]) for r in rows if r.get(key) not in (None, "")]
    return min(values) if values else None


def test_cer_from_results(run_dir):
    path = os.path.join(run_dir, "results.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        results = json.load(f)
    for entry in results.get("test_metrics", []):
        if "test/CER" in entry:
            return float(entry["test/CER"])
    return None


def params_from_results(run_dir):
    path = os.path.join(run_dir, "results.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f).get("trainable_params")


def collect():
    rows = []
    for run_dir in sorted(glob.glob(os.path.join(RUNS_DIR, "*/"))):
        run_dir = run_dir.rstrip("/\\")
        name = os.path.basename(run_dir)  # e.g. gru_ctc_500hz
        model, _, rate = name.rpartition("_")
        rate = rate.removesuffix("hz")

        metrics = read_metrics(run_dir)
        params = params_from_results(run_dir)
        rows.append({
            "name": name,
            "model": model,
            "rate_hz": rate,
            "best_train_cer": best_value(metrics, "train/CER"),
            "best_val_cer": best_value(metrics, "val/CER"),
            "test_cer": test_cer_from_results(run_dir),
            "trainable_params": params,
            "train_time_s": read_text(os.path.join(run_dir, "time")),
            "status": read_text(os.path.join(run_dir, "status")),
        })
    # Group by model, then sort by sampling rate numerically (250 < 500 <
    # 1000 < 2000) instead of alphabetically by folder name.
    rows.sort(key=lambda r: (
        r["model"],
        int(r["rate_hz"]) if r["rate_hz"].isdigit() else float("inf"),
    ))
    return rows


def fmt(value, digits=2):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_csv(rows):
    path = os.path.join(RUNS_DIR, "summary.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for r in rows:
            writer.writerow([
                r["model"], r["rate_hz"], fmt(r["best_train_cer"]),
                fmt(r["best_val_cer"]), fmt(r["test_cer"]),
                fmt(r["trainable_params"], 0), r["train_time_s"], r["status"],
            ])
    print(f"Wrote {path}")


def write_markdown(rows):
    path = os.path.join(RUNS_DIR, "summary.md")
    header = ("| Model | Rate (Hz) | Best train CER | Best val CER | Test CER "
              "| Trainable params | Train time (s) | Status |")
    lines = [header, "|" + "---|" * 8]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['rate_hz']} | {fmt(r['best_train_cer'])} "
            f"| {fmt(r['best_val_cer'])} | {fmt(r['test_cer'])} "
            f"| {fmt(r['trainable_params'], 0)} | {r['train_time_s']} | {r['status']} |"
        )
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {path}")


def plot_cer(rows):
    runs = [r for r in rows if r["best_val_cer"] is not None or r["test_cer"] is not None]
    if not runs:
        print("No CER values found; skipping CER chart.")
        return
    pretty_model = {"gru_ctc": "GRU", "tds_conv_ctc": "TDS"}
    labels = [
        f"{pretty_model.get(r['model'], r['model'])}\n{r['rate_hz']} Hz"
        for r in runs
    ]
    series = [
        ("best train CER", [r["best_train_cer"] or 0 for r in runs]),
        ("best val CER", [r["best_val_cer"] or 0 for r in runs]),
        ("test CER", [r["test_cer"] or 0 for r in runs]),
    ]
    width = 0.27
    xs = range(len(runs))
    fig, ax = plt.subplots(figsize=(max(7, 1.6 * len(runs)), 4.5))
    for i, (label, values) in enumerate(series):
        offsets = [x + (i - 1) * width for x in xs]
        bars = ax.bar(offsets, values, width, label=label)
        ax.bar_label(bars, fmt="%.1f", fontsize=7)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("CER (as logged)")
    ax.set_title("Character error rate per run (lower is better)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(RUNS_DIR, "cer_comparison.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Wrote {path}")


def main():
    if not os.path.isdir(RUNS_DIR):
        print(f"No {RUNS_DIR}/ folder yet; nothing to summarize.")
        return
    rows = collect()
    if not rows:
        print(f"No runs found under {RUNS_DIR}/.")
        return
    write_csv(rows)
    write_markdown(rows)
    plot_cer(rows)


if __name__ == "__main__":
    main()
