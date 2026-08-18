#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/runs/omniglot-loss-bound-sweep}"
SUMMARY_DIR="${SUMMARY_DIR:-$ROOT_DIR/runs/omniglot-loss-bound-summary}"
GPU_LIST="${GPU_LIST:-0}"
SEEDS="${SEEDS:-2026,2027,2028,2029,2030}"
N_TASKS="${N_TASKS:-16,32,64,128}"
QUERY_SHOTS="${QUERY_SHOTS:-1,2,4,8}"
PROTOCOLS="${PROTOCOLS:-fixed_updates,fixed_passes}"
FIXED_UPDATES="${FIXED_UPDATES:-1000}"
REFERENCE_N="${REFERENCE_N:-128}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-500}"
LOCK_NAMESPACE="${LOCK_NAMESPACE:-primary}"
RUN_SUMMARY="${RUN_SUMMARY:-1}"

export PYTHONPATH="$ROOT_DIR/src"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${ROOT_DIR}/.cache/xdg}"
export TORCH_HOME="${TORCH_HOME:-${ROOT_DIR}/.cache/torch}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${ROOT_DIR}/.cache/matplotlib}"
mkdir -p "$OUTPUT_ROOT" "$SUMMARY_DIR" "$OUTPUT_ROOT/logs"

IFS=',' read -r -a gpu_array <<< "$GPU_LIST"
IFS=',' read -r -a seed_array <<< "$SEEDS"
IFS=',' read -r -a n_array <<< "$N_TASKS"
IFS=',' read -r -a query_array <<< "$QUERY_SHOTS"
IFS=',' read -r -a protocol_array <<< "$PROTOCOLS"

jobs=()
for protocol in "${protocol_array[@]}"; do
  for n_tasks in "${n_array[@]}"; do
    if [[ "$protocol" == "fixed_updates" ]]; then
      steps="$FIXED_UPDATES"
    else
      steps=$(( (FIXED_UPDATES * n_tasks + REFERENCE_N - 1) / REFERENCE_N ))
    fi
    for query_shot in "${query_array[@]}"; do
      for seed in "${seed_array[@]}"; do
        jobs+=("$protocol,$n_tasks,$query_shot,$seed,$steps")
      done
    done
  done
done

run_job() {
  local gpu="$1"
  local specification="$2"
  local protocol n_tasks query_shot seed steps
  IFS=',' read -r protocol n_tasks query_shot seed steps <<< "$specification"
  local label="${protocol}-n${n_tasks}-q${query_shot}-seed${seed}"
  local output_dir="$OUTPUT_ROOT/$label"
  local log_path="$OUTPUT_ROOT/logs/$label.log"
  if [[ -f "$output_dir/COMPLETE" ]]; then
    printf 'skip complete %s\n' "$label"
    return 0
  fi
  if [[ -d "$output_dir" ]] && [[ -n "$(find "$output_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    printf 'refusing incomplete nonempty output %s\n' "$output_dir" >&2
    return 2
  fi
  printf 'start gpu=%s %s\n' "$gpu" "$label"
  CUDA_VISIBLE_DEVICES="$gpu" "${PYTHON_BIN}" \
    "$ROOT_DIR/experiments/omniglot_loss_bound_sweep.py" \
    --device cuda:0 \
    --output-dir "$output_dir" \
    --protocol "$protocol" \
    --n-tasks "$n_tasks" \
    --query-shot "$query_shot" \
    --seed "$seed" \
    --steps "$steps" \
    >"$log_path" 2>&1
  printf 'done gpu=%s %s\n' "$gpu" "$label"
}

worker() {
  local gpu="$1"
  local worker_index="$2"
  local worker_count="$3"
  local lock_path=\
"/tmp/pmlr-loss-bound-${LOCK_NAMESPACE}-gpu-${gpu}.lock"
  exec 9>"$lock_path"
  if ! flock -n 9; then
    printf 'GPU worker lock is held: %s\n' "$lock_path" >&2
    return 3
  fi
  local index
  for index in "${!jobs[@]}"; do
    if (( index % worker_count == worker_index )); then
      run_job "$gpu" "${jobs[$index]}"
    fi
  done
}

worker_count="${#gpu_array[@]}"
pids=()
for worker_index in "${!gpu_array[@]}"; do
  worker "${gpu_array[$worker_index]}" "$worker_index" "$worker_count" &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
if (( status != 0 )); then
  printf 'one or more workers failed\n' >&2
  exit "$status"
fi

if [[ "$RUN_SUMMARY" == "0" ]]; then
  printf 'loss-bound workers complete; summary disabled\n'
  exit 0
fi

expected_count="${#jobs[@]}"
complete_count="$(find "$OUTPUT_ROOT" -mindepth 2 -maxdepth 2 -name COMPLETE | wc -l)"
if [[ "$complete_count" -ne "$expected_count" ]]; then
  printf 'matrix incomplete: expected=%s complete=%s\n' "$expected_count" "$complete_count" >&2
  exit 4
fi

"${PYTHON_BIN}" "$ROOT_DIR/experiments/summarize_loss_bound_sweep.py" \
  --input-root "$OUTPUT_ROOT" \
  --output-dir "$SUMMARY_DIR" \
  --expected-seeds "${#seed_array[@]}" \
  --bootstrap-samples "$BOOTSTRAP_SAMPLES"

printf 'loss-bound sweep complete: %s runs\n' "$complete_count"
