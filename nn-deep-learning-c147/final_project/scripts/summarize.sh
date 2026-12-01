#!/usr/bin/env bash
# Print a comparison table of every finished run under logs/runs/.
#
# Usage (from the final_project folder):
#   bash scripts/summarize.sh
#
# Columns: model, sampling rate, val CER (used for model selection), test CER
# (reported), trainable parameters, training time, exit status.
# A value of "n/a" means that run's log didn't contain it (e.g. still running,
# crashed, or the log format differs).

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

extract_metric() {
  # $1 = log file, $2 = metric key, e.g. test/CER
  grep -o "'$2': [0-9.eE+-]*" "$1" 2>/dev/null | tail -1 | awk -F': ' '{print $2}'
}

extract_params() {
  # Lightning's model summary line, e.g. "Trainable params: 4.4 M"
  grep -m1 -o "Trainable params: [^ ]* *[MK]\?" "$1" 2>/dev/null \
    | sed 's/Trainable params: //'
}

shopt -s nullglob
dirs=(logs/runs/*/)
if [[ ${#dirs[@]} -eq 0 ]]; then
  echo "No runs found under logs/runs/."
  exit 0
fi

printf "%-14s %8s %12s %12s %16s %12s %8s\n" \
  "model" "rate" "val CER" "test CER" "trainable params" "train time" "status"
printf "%-14s %8s %12s %12s %16s %12s %8s\n" \
  "-----" "----" "-------" "--------" "----------------" "----------" "------"

for dir in "${dirs[@]}"; do
  dir="${dir%/}"
  name="$(basename "${dir}")"        # e.g. gru_ctc_500hz
  model="${name%_*}"                 # gru_ctc
  rate="${name##*_}"; rate="${rate%hz}"
  log="${dir}/run.log"

  val_cer=$(extract_metric "${log}" "val/CER")
  test_cer=$(extract_metric "${log}" "test/CER")
  params=$(extract_params "${log}")
  secs=$(cat "${dir}/time" 2>/dev/null || echo "n/a")
  status=$(cat "${dir}/status" 2>/dev/null || echo "n/a")

  printf "%-14s %8s %12s %12s %16s %11ss %8s\n" \
    "${model}" "${rate}" "${val_cer:-n/a}" "${test_cer:-n/a}" \
    "${params:-n/a}" "${secs}" "${status}"
done
