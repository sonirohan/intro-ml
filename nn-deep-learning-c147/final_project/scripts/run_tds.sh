#!/usr/bin/env bash
# Train the baseline TDS convolutional model at one sampling rate.
#
# Usage (from the final_project folder, on the VM):
#   bash scripts/run_tds.sh          # 2000 Hz (native, baseline)
#   bash scripts/run_tds.sh 500      # 500 Hz
#   SMOKE=1 bash scripts/run_tds.sh 250   # one-batch smoke test
#
# Results: logs/runs/tds_conv_ctc_<rate>hz/

source "$(dirname "${BASH_SOURCE[0]}")/run_common.sh"

run_training tds_conv_ctc "${1:-2000}"
