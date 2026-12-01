#!/usr/bin/env bash
# Summarize every run under logs/runs/ and regenerate all graphs.
#
# Usage (from the final_project folder):
#   bash scripts/summarize.sh
#
# Writes to logs/runs/:
#   summary.csv, summary.md      one row per run: best train/val CER, test CER,
#                                parameters, training time, status
#   cer_comparison.png           bar chart of those CER values per run
#   loss_comparison.png          training and validation loss, all runs
#   <run>/loss.png               training and validation loss, one run

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

if ! python scripts/summarize.py; then
  echo "Warning: summary failed" >&2
fi

echo
if ! python scripts/plot_loss.py --all; then
  echo "Warning: loss plotting failed" >&2
fi
