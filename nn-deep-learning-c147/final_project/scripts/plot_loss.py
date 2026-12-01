#!/usr/bin/env python3
"""Plot training loss curves from the Lightning CSV logs written by each run.

Per run (written to <run_dir>/loss.png):
  left:  training loss vs. global step (raw + exponential moving average)
  right: validation loss vs. epoch

Comparison of all runs (written to logs/runs/loss_comparison.png):
  left:  smoothed training loss vs. step, one line per run
  right: validation loss vs. epoch, one line per run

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
    """Return (train_steps, train_loss, val_epochs, val_loss) for a run, or None."""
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

    train_steps, train_loss = series("step", "train/loss")
    val_epochs, val_loss = series("epoch", "val/loss")
    return train_steps, train_loss, val_epochs, val_loss


def ema(values, alpha=0.2):
    """Exponential moving average, to make noisy per-step loss readable."""
    out, avg = [], None
    for v in values:
        avg = v if avg is None else alpha * v + (1 - alpha) * avg
        out.append(avg)
    return out


def plot_run(run_dir):
    data = read_metrics(run_dir)
    if data is None:
        print(f"No metrics.csv found in {run_dir}; skipping.")
        return None
    train_steps, train_loss, val_epochs, val_loss = data

    fig, (ax_train, ax_val) = plt.subplots(1, 2, figsize=(11, 4))
    fig.suptitle(os.path.basename(os.path.normpath(run_dir)))

    if train_steps:
        ax_train.plot(train_steps, train_loss, alpha=0.3, label="raw")
        ax_train.plot(train_steps, ema(train_loss), label="smoothed (EMA)")
        ax_train.legend()
    ax_train.set_xlabel("training step")
    ax_train.set_ylabel("training loss (CTC)")
    ax_train.set_title("Training loss")
    ax_train.grid(alpha=0.3)

    if val_epochs:
        ax_val.plot(val_epochs, val_loss, marker="o")
    ax_val.set_xlabel("epoch")
    ax_val.set_ylabel("validation loss (CTC)")
    ax_val.set_title("Validation loss")
    ax_val.grid(alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(run_dir, "loss.png")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Wrote {out_path}")
    return out_path


def plot_comparison(run_dirs):
    fig, (ax_train, ax_val) = plt.subplots(1, 2, figsize=(12, 4.5))
    plotted = 0
    for run_dir in run_dirs:
        data = read_metrics(run_dir)
        if data is None:
            continue
        train_steps, train_loss, val_epochs, val_loss = data
        label = os.path.basename(os.path.normpath(run_dir))
        if train_steps:
            ax_train.plot(train_steps, ema(train_loss), label=label)
        if val_epochs:
            ax_val.plot(val_epochs, val_loss, marker="o", label=label)
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return None

    ax_train.set_xlabel("training step")
    ax_train.set_ylabel("training loss (CTC, smoothed)")
    ax_train.set_title("Training loss, all runs")
    ax_train.grid(alpha=0.3)
    ax_train.legend(fontsize=8)

    ax_val.set_xlabel("epoch")
    ax_val.set_ylabel("validation loss (CTC)")
    ax_val.set_title("Validation loss, all runs")
    ax_val.grid(alpha=0.3)
    ax_val.legend(fontsize=8)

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
