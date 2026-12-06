#!/usr/bin/env python3
"""Plot training curves from the Lightning CSV logs written by each run.

Per run (written to <run_dir>/loss.png), 2 rows:
  top-left:     training loss vs. global step (raw + exponential moving average)
  top-right:    validation loss vs. epoch
  bottom-left:  training CER vs. epoch
  bottom-right: validation CER vs. epoch

Comparison of all runs (written to logs/runs/loss_comparison.png), same layout:
  one line per run in each panel.

CER is the character error rate as logged by the model (lower is better).

Usage (from the final_project folder):
  python scripts/plot_loss.py logs/runs/gru_ctc_500hz     # one run
  python scripts/plot_loss.py --all                        # every run + comparison
"""

import argparse
import csv
import glob
import os

import matplotlib

matplotlib.use("Agg")  # no display needed on the VM
import matplotlib.pyplot as plt  # noqa: E402

RUNS_DIR = os.path.join("logs", "runs")


def read_metrics(run_dir):
    """Return a dict of series for a run, or None if there is no metrics.csv.

    Keys: train_loss (x=step), val_loss (x=epoch),
          train_cer (x=epoch), val_cer (x=epoch).
    Each value is a pair (xs, ys).
    """
    paths = sorted(
        glob.glob(os.path.join(run_dir, "**", "metrics.csv"), recursive=True)
    )
    if not paths:
        return None
    with open(paths[-1], newline="") as f:
        rows = list(csv.DictReader(f))

    def series(x_key, y_key):
        xs, ys = [], []
        for row in rows:
            x, y = row.get(x_key), row.get(y_key)
            if x not in (None, "") and y not in (None, ""):
                xs.append(float(x))
                ys.append(float(y))
        return xs, ys

    return {
        "train_loss": series("step", "train/loss"),
        "val_loss": series("epoch", "val/loss"),
        "train_cer": series("epoch", "train/CER"),
        "val_cer": series("epoch", "val/CER"),
    }


def ema(values, alpha=0.2):
    """Exponential moving average, to make noisy per-step loss readable."""
    out, avg = [], None
    for v in values:
        avg = v if avg is None else alpha * v + (1 - alpha) * avg
        out.append(avg)
    return out


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)


def plot_run(run_dir):
    data = read_metrics(run_dir)
    if data is None:
        print(f"No metrics.csv found in {run_dir}; skipping.")
        return None

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    (ax_tl, ax_tr), (ax_bl, ax_br) = axes
    fig.suptitle(os.path.basename(os.path.normpath(run_dir)))

    steps, loss = data["train_loss"]
    if steps:
        ax_tl.plot(steps, loss, alpha=0.3, label="raw")
        ax_tl.plot(steps, ema(loss), label="smoothed (EMA)")
        ax_tl.legend()
    _style(ax_tl, "Training loss", "training step", "training loss (CTC)")

    epochs, val_loss = data["val_loss"]
    if epochs:
        ax_tr.plot(epochs, val_loss, marker="o")
    _style(ax_tr, "Validation loss", "epoch", "validation loss (CTC)")

    epochs, train_cer = data["train_cer"]
    if epochs:
        ax_bl.plot(epochs, train_cer, marker="o")
    _style(ax_bl, "Training CER", "epoch", "training CER")

    epochs, val_cer = data["val_cer"]
    if epochs:
        ax_br.plot(epochs, val_cer, marker="o", color="tab:orange")
    _style(ax_br, "Validation CER", "epoch", "validation CER")

    fig.tight_layout()
    out_path = os.path.join(run_dir, "loss.png")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Wrote {out_path}")
    return out_path


def plot_comparison(run_dirs):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    (ax_tl, ax_tr), (ax_bl, ax_br) = axes
    plotted = 0
    for run_dir in run_dirs:
        data = read_metrics(run_dir)
        if data is None:
            continue
        label = os.path.basename(os.path.normpath(run_dir))
        steps, loss = data["train_loss"]
        if steps:
            ax_tl.plot(steps, ema(loss), label=label)
        epochs, val_loss = data["val_loss"]
        if epochs:
            ax_tr.plot(epochs, val_loss, marker="o", label=label)
        epochs, train_cer = data["train_cer"]
        if epochs:
            ax_bl.plot(epochs, train_cer, marker="o", label=label)
        epochs, val_cer = data["val_cer"]
        if epochs:
            ax_br.plot(epochs, val_cer, marker="o", label=label)
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return None

    _style(ax_tl, "Training loss, all runs", "training step",
           "training loss (CTC, smoothed)")
    _style(ax_tr, "Validation loss, all runs", "epoch", "validation loss (CTC)")
    _style(ax_bl, "Training CER, all runs", "epoch", "training CER")
    _style(ax_br, "Validation CER, all runs", "epoch", "validation CER")
    for ax in (ax_tl, ax_tr, ax_bl, ax_br):
        ax.legend(fontsize=8)

    fig.tight_layout()
    os.makedirs(RUNS_DIR, exist_ok=True)
    out_path = os.path.join(RUNS_DIR, "loss_comparison.png")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Wrote {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dirs", nargs="*", help="run folders to plot")
    parser.add_argument(
        "--all", action="store_true",
        help="plot every run under logs/runs/ plus a comparison chart",
    )
    args = parser.parse_args()

    run_dirs = list(args.run_dirs)
    if args.all:
        run_dirs = sorted(
            d for d in glob.glob(os.path.join(RUNS_DIR, "*")) if os.path.isdir(d)
        )
    if not run_dirs:
        parser.error("give at least one run folder, or use --all")

    for run_dir in run_dirs:
        plot_run(run_dir)
    if args.all:
        plot_comparison(run_dirs)


if __name__ == "__main__":
    main()
