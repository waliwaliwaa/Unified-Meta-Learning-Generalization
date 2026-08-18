#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/runs/fc100-revision-matrix}"
SUMMARY_DIR="${SUMMARY_DIR:-${ROOT_DIR}/runs/fc100-revision-summary}"
GPU_LIST="${GPU_LIST:-0}"
STEPS="${STEPS:-5000}"
MEASURE_EVERY="${MEASURE_EVERY:-500}"
CHANNELS="${CHANNELS:-64}"
INNER_LR="${INNER_LR:-0.1}"
OUTER_LR="${OUTER_LR:-0.01}"
GPU_UTIL_THRESHOLD="${GPU_UTIL_THRESHOLD:-25}"
GPU_IDLE_SAMPLES="${GPU_IDLE_SAMPLES:-2}"

export PYTHONPATH="${ROOT_DIR}/src"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${ROOT_DIR}/.cache/xdg}"
export TORCH_HOME="${TORCH_HOME:-${ROOT_DIR}/.cache/torch}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${ROOT_DIR}/.cache/matplotlib}"
mkdir -p "${OUTPUT_ROOT}" "${SUMMARY_DIR}"

IFS=',' read -r -a gpus <<< "${GPU_LIST}"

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

run_one() {
  local gpu="$1"
  local label="$2"
  local shot="$3"
  local seed="$4"
  local inner_noise="$5"
  local outer_noise="$6"
  local output_dir="${OUTPUT_ROOT}/${label}-${shot}shot-seed${seed}"
  local log_file="${OUTPUT_ROOT}/${label}-${shot}shot-seed${seed}.log"
  if [[ -s "${output_dir}/summary.json" ]]; then
    printf 'skip complete %s\n' "${output_dir}"
    return 0
  fi
  if [[ -d "${output_dir}" ]] && [[ -n "$(find "${output_dir}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    printf 'refusing incomplete nonempty output %s\n' "${output_dir}" >&2
    return 3
  fi
  wait_for_gpu "${gpu}"
  printf 'start gpu=%s label=%s shot=%s seed=%s\n' \
    "${gpu}" "${label}" "${shot}" "${seed}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" \
    "${ROOT_DIR}/experiments/omniglot_meta_sgld.py" \
    --dataset fc100 \
    --device cuda:0 \
    --seed "${seed}" \
    --shot "${shot}" \
    --query-shot 5 \
    --inner-steps 5 \
    --steps "${STEPS}" \
    --measure-every "${MEASURE_EVERY}" \
    --n-train-episodes 1024 \
    --n-eval-episodes 200 \
    --meta-batch-size 4 \
    --mc-samples 8 \
    --cmi-samples 8 \
    --channels "${CHANNELS}" \
    --inner-lr "${INNER_LR}" \
    --outer-lr "${OUTER_LR}" \
    --inner-noise-var "${inner_noise}" \
    --outer-noise-var "${outer_noise}" \
    --output-dir "${output_dir}" \
    >"${log_file}" 2>&1
  printf 'done gpu=%s label=%s shot=%s seed=%s\n' \
    "${gpu}" "${label}" "${shot}" "${seed}"
}

jobs=()
for seed in 2026 2027 2028 2029 2030; do
  for shot in 1 5; do
    jobs+=("base,${shot},${seed},1e-6,1e-8")
  done
done
for multiplier in 10 100; do
  if [[ "${multiplier}" -eq 10 ]]; then
    inner_noise=1e-5
    outer_noise=1e-7
  else
    inner_noise=1e-4
    outer_noise=1e-6
  fi
  for seed in 2026 2027 2028; do
    jobs+=("noise${multiplier}x,5,${seed},${inner_noise},${outer_noise}")
  done
done

worker() {
  local gpu="$1"
  local worker_index="$2"
  local worker_count="$3"
  local lock_path="/tmp/fc100-trajectory-20260804-gpu-${gpu}.lock"
  exec 9>"${lock_path}"
  flock -n 9 || {
    printf 'GPU worker lock is held: %s\n' "${lock_path}" >&2
    return 4
  }
  local index label shot seed inner_noise outer_noise
  for index in "${!jobs[@]}"; do
    if (( index % worker_count == worker_index )); then
      IFS=',' read -r label shot seed inner_noise outer_noise <<< "${jobs[$index]}"
      run_one \
        "${gpu}" "${label}" "${shot}" "${seed}" \
        "${inner_noise}" "${outer_noise}"
    fi
  done
}

pids=()
for worker_index in "${!gpus[@]}"; do
  worker \
    "${gpus[$worker_index]}" "${worker_index}" "${#gpus[@]}" &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "${pid}" || status=1
done
if (( status != 0 )); then
  exit "${status}"
fi

"${PYTHON_BIN}" "${ROOT_DIR}/experiments/summarize_omniglot_matrix.py" \
  --input-root "${OUTPUT_ROOT}" \
  --output-dir "${SUMMARY_DIR}" \
  --bootstrap-samples 10000

printf 'FC100 trajectory matrix complete: %s runs\n' \
  "$(find "${OUTPUT_ROOT}" -mindepth 2 -maxdepth 2 -name summary.json | wc -l)"
