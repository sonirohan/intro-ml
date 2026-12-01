#!/usr/bin/env bash
# Train the bidirectional GRU model at one sampling rate.
#
# Usage (from the final_project folder, on the VM):
#   bash scripts/run_gru.sh          # 2000 Hz (native)
#   bash scripts/run_gru.sh 500      # 500 Hz
#   SMOKE=1 bash scripts/run_gru.sh 250   # one-batch smoke test
#
# Results: logs/runs/gru_ctc_<rate>hz/

source "$(dirname "${BASH_SOURCE[0]}")/run_common.sh"

run_training gru_ctc "${1:-2000}"
