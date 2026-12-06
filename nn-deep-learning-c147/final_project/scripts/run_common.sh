#!/usr/bin/env bash
# Shared helper sourced by run_tds.sh and run_gru.sh. Not meant to be run directly.
#
# run_training MODEL RATE_HZ
#   MODEL    Hydra model config name, e.g. tds_conv_ctc or gru_ctc
#   RATE_HZ  one of 2000 1000 500 250
#
# Honors SMOKE=1 for a one-batch smoke test.
# Honors EPOCHS=N to cap training at N epochs (default: the config's max_epochs).
# Writes to logs/runs/<model>_<rate>hz/: run.log (full stdout), time, status.

run_training() {
  local model="$1"
  local rate="$2"

  case "${rate}" in
    2000|1000|500|250) ;;
    *)
      echo "Unsupported sampling rate '${rate}'. Use 2000, 1000, 500 or 250." >&2
      return 2
      ;;
  esac

  # Always run from the final_project folder (the one containing config/).
  cd "$(dirname "${BASH_SOURCE[0]}")/.." || return 1

  local run_dir="logs/runs/${model}_${rate}hz"
  mkdir -p "${run_dir}"
  local log="${run_dir}/run.log"

  local args=(
    "user=single_user"
    "model=${model}"
    "sampling=hz${rate}"
    "trainer.accelerator=gpu"
    "trainer.devices=1"
    # The VM has 1 CPU. The base config asks for 4 data workers, which starves
    # the machine (including SSH) during training.
    "num_workers=1"
    # Separate working dir per run so checkpoints can't leak between runs
    # (train.py resumes from ./checkpoints in the working dir).
    "hydra.job.chdir=true"
    "hydra.run.dir=${run_dir}"
  )
  if [[ "${SMOKE:-0}" == "1" ]]; then
    # "+" appends a key that isn't already in the config (Hydra requires it).
    args+=("+trainer.fast_dev_run=true")
  fi
  if [[ -n "${EPOCHS:-}" ]]; then
    args+=("trainer.max_epochs=${EPOCHS}")
  fi

  echo "=== Training ${model} at ${rate} Hz (log: ${log}) ==="
  local start end status
  start=$(date +%s)
  python -m emg2qwerty.train "${args[@]}" 2>&1 | tee "${log}"
  status=${PIPESTATUS[0]}
  end=$(date +%s)

  echo "$((end - start))" > "${run_dir}/time"
  echo "${status}" > "${run_dir}/status"
  if [[ "${status}" -ne 0 ]]; then
    echo "!!! ${model} at ${rate} Hz exited with status ${status}; see ${log}" >&2
  fi

  # Training-loss graph from metrics.csv (saved as <run_dir>/loss.png).
  # Plotting failures shouldn't mask the training result.
  python scripts/plot_loss.py "${run_dir}" || \
    echo "Warning: could not plot loss for ${run_dir}" >&2

  return "${status}"
}
