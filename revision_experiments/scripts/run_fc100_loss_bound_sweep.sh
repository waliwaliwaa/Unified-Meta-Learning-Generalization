#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${PMLR_DATA_ROOT:-$(cd "${ROOT_DIR}/.." && pwd)/data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/runs/fc100-loss-bound-sweep}"
SUMMARY_DIR="${SUMMARY_DIR:-${ROOT_DIR}/runs/fc100-loss-bound-summary-10seeds}"
GPU_LIST="${GPU_LIST:-0}"
SEEDS="${SEEDS:-2026,2027,2028,2029,2030,2031,2032,2033,2034,2035}"
N_TASKS="${N_TASKS:-16,32,64,128}"
QUERY_SHOTS="${QUERY_SHOTS:-1,2,4,8}"
PROTOCOLS="${PROTOCOLS:-fixed_updates,fixed_passes}"
FIXED_UPDATES="${FIXED_UPDATES:-2000}"
REFERENCE_N="${REFERENCE_N:-128}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-2000}"
CHANNELS="${CHANNELS:-64}"
INNER_LR="${INNER_LR:-0.1}"
OUTER_LR="${OUTER_LR:-0.01}"
GPU_UTIL_THRESHOLD="${GPU_UTIL_THRESHOLD:-25}"
GPU_IDLE_SAMPLES="${GPU_IDLE_SAMPLES:-2}"

export PYTHONPATH="${ROOT_DIR}/src"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${ROOT_DIR}/.cache/xdg}"
export TORCH_HOME="${TORCH_HOME:-${ROOT_DIR}/.cache/torch}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${ROOT_DIR}/.cache/matplotlib}"
mkdir -p "${OUTPUT_ROOT}" "${SUMMARY_DIR}" "${OUTPUT_ROOT}/logs"

IFS=',' read -r -a gpus <<< "${GPU_LIST}"
IFS=',' read -r -a seeds <<< "${SEEDS}"
IFS=',' read -r -a task_counts <<< "${N_TASKS}"
IFS=',' read -r -a query_shots <<< "${QUERY_SHOTS}"
IFS=',' read -r -a protocols <<< "${PROTOCOLS}"

wait_for_gpu() {
  local gpu="$1"
  local idle=0
  local utilization
  while (( idle < GPU_IDLE_SAMPLES )); do
    utilization="$(
      nvidia-smi --id="${gpu}" --query-gpu=utilization.gpu \
        --format=csv,noheader,nounits | tr -d ' '
    )"
    if [[ "${utilization}" =~ ^[0-9]+$ ]] && \
      (( utilization <= GPU_UTIL_THRESHOLD )); then
      idle=$((idle + 1))
    else
      idle=0
    fi
    if (( idle < GPU_IDLE_SAMPLES )); then
      sleep 15
    fi
  done
}

jobs=()
for protocol in "${protocols[@]}"; do
  for n_tasks in "${task_counts[@]}"; do
    if [[ "${protocol}" == "fixed_updates" ]]; then
      steps="${FIXED_UPDATES}"
    else
      steps=$(( (FIXED_UPDATES * n_tasks + REFERENCE_N - 1) / REFERENCE_N ))
    fi
    for query_shot in "${query_shots[@]}"; do
      for seed in "${seeds[@]}"; do
        jobs+=("${protocol},${n_tasks},${query_shot},${seed},${steps}")
      done
    done
  done
done

run_job() {
  local gpu="$1"
  local spec="$2"
  local protocol n_tasks query_shot seed steps
  IFS=',' read -r protocol n_tasks query_shot seed steps <<< "${spec}"
  local label="${protocol}-n${n_tasks}-q${query_shot}-seed${seed}"
  local output_dir="${OUTPUT_ROOT}/${label}"
  local log_path="${OUTPUT_ROOT}/logs/${label}.log"
  if [[ -f "${output_dir}/COMPLETE" ]]; then
    printf 'skip complete %s\n' "${label}"
    return 0
  fi
  if [[ -d "${output_dir}" ]] && [[ -n "$(find "${output_dir}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    printf 'refusing incomplete nonempty output %s\n' "${output_dir}" >&2
    return 2
  fi
  wait_for_gpu "${gpu}"
  printf 'start gpu=%s %s\n' "${gpu}" "${label}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" \
    "${ROOT_DIR}/experiments/omniglot_loss_bound_sweep.py" \
    --dataset fc100 \
    --cache-path "${DATA_ROOT}/fc100/fc100_32x32.pt" \
    --fc100-class-pool train \
    --class-pairing-policy pair_disjoint_reuse \
    --device cuda:0 \
    --output-dir "${output_dir}" \
    --protocol "${protocol}" \
    --n-tasks "${n_tasks}" \
    --max-n-tasks 128 \
    --query-shot "${query_shot}" \
    --max-query-shot 8 \
    --seed "${seed}" \
    --steps "${steps}" \
    --channels "${CHANNELS}" \
    --inner-lr "${INNER_LR}" \
    --outer-lr "${OUTER_LR}" \
    >"${log_path}" 2>&1
  printf 'done gpu=%s %s\n' "${gpu}" "${label}"
}

worker() {
  local gpu="$1"
  local worker_index="$2"
  local worker_count="$3"
  local lock_path="/tmp/fc100-loss-bound-20260804-gpu-${gpu}.lock"
  exec 9>"${lock_path}"
  flock -n 9 || {
    printf 'GPU worker lock is held: %s\n' "${lock_path}" >&2
    return 3
  }
  local index
  for index in "${!jobs[@]}"; do
    if (( index % worker_count == worker_index )); then
      run_job "${gpu}" "${jobs[$index]}"
    fi
  done
}

pids=()
for worker_index in "${!gpus[@]}"; do
  worker "${gpus[$worker_index]}" "${worker_index}" "${#gpus[@]}" &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "${pid}" || status=1
done
if (( status != 0 )); then
  exit "${status}"
fi

expected_count="${#jobs[@]}"
complete_count="$(find "${OUTPUT_ROOT}" -mindepth 2 -maxdepth 2 -name COMPLETE | wc -l)"
if [[ "${complete_count}" -ne "${expected_count}" ]]; then
  printf 'matrix incomplete: expected=%s complete=%s\n' \
    "${expected_count}" "${complete_count}" >&2
  exit 4
fi

"${PYTHON_BIN}" "${ROOT_DIR}/experiments/summarize_loss_bound_sweep.py" \
  --input-root "${OUTPUT_ROOT}" \
  --output-dir "${SUMMARY_DIR}" \
  --expected-seeds "${#seeds[@]}" \
  --bootstrap-samples "${BOOTSTRAP_SAMPLES}" \
  --bootstrap-seed 20260804

printf 'FC100 loss-bound sweep complete: %s runs\n' "${complete_count}"
