#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/runs/omniglot-revision-matrix}"
GPU_LIST="${GPU_LIST:-0}"
CACHE_ROOT="${PMLR_CACHE_ROOT:-${ROOT_DIR}/.cache}"

IFS=',' read -r -a GPUS <<< "${GPU_LIST}"
if [[ "${#GPUS[@]}" -eq 0 ]]; then
  echo "GPU_LIST must contain at least one GPU index" >&2
  exit 2
fi

mkdir -p "${OUTPUT_ROOT}"
export PYTHONPATH="${ROOT_DIR}/src"
export TORCH_HOME="${TORCH_HOME:-${CACHE_ROOT}/torch}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${CACHE_ROOT}/xdg}"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}/huggingface}"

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
    echo "SKIP completed ${output_dir}"
    return 0
  fi
  if [[ -e "${output_dir}/trajectory.jsonl" ]]; then
    echo "REFUSE incomplete non-resumable output ${output_dir}" >&2
    return 3
  fi

  echo "START gpu=${gpu} label=${label} shot=${shot} seed=${seed}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" \
    "${ROOT_DIR}/experiments/omniglot_meta_sgld.py" \
    --dataset omniglot \
    --device cuda:0 \
    --seed "${seed}" \
    --shot "${shot}" \
    --query-shot 5 \
    --inner-steps 5 \
    --steps 1000 \
    --measure-every 100 \
    --n-train-episodes 512 \
    --n-eval-episodes 100 \
    --meta-batch-size 4 \
    --mc-samples 8 \
    --cmi-samples 8 \
    --channels 32 \
    --inner-lr 0.4 \
    --outer-lr 0.02 \
    --inner-noise-var "${inner_noise}" \
    --outer-noise-var "${outer_noise}" \
    --output-dir "${output_dir}" \
    >"${log_file}" 2>&1
  echo "DONE gpu=${gpu} label=${label} shot=${shot} seed=${seed}"
}

jobs=()
for seed in 2026 2027 2028 2029 2030; do
  for shot in 1 5; do
    jobs+=("base ${shot} ${seed} 1e-6 1e-8")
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
  # The paper-facing sensitivity comparison is deliberately 5-shot only.
  # Legacy single-seed 1-shot diagnostics remain on disk but are not expanded.
  jobs+=("noise${multiplier}x 5 2026 ${inner_noise} ${outer_noise}")
done

# Keep the four new jobs contiguous so a four-GPU launch runs them together
# after all twelve already-complete base/noise jobs have been skipped.
for multiplier in 10 100; do
  if [[ "${multiplier}" -eq 10 ]]; then
    inner_noise=1e-5
    outer_noise=1e-7
  else
    inner_noise=1e-4
    outer_noise=1e-6
  fi
  for seed in 2027 2028; do
    jobs+=("noise${multiplier}x 5 ${seed} ${inner_noise} ${outer_noise}")
  done
done

failure=0
for ((offset=0; offset<${#jobs[@]}; offset+=${#GPUS[@]})); do
  pids=()
  descriptions=()
  for ((slot=0; slot<${#GPUS[@]}; slot++)); do
    index=$((offset + slot))
    if [[ "${index}" -ge "${#jobs[@]}" ]]; then
      break
    fi
    read -r label shot seed inner_noise outer_noise <<< "${jobs[index]}"
    run_one \
      "${GPUS[slot]}" \
      "${label}" \
      "${shot}" \
      "${seed}" \
      "${inner_noise}" \
      "${outer_noise}" &
    pids+=("$!")
    descriptions+=("${label}-${shot}shot-seed${seed}")
  done

  for ((slot=0; slot<${#pids[@]}; slot++)); do
    if ! wait "${pids[slot]}"; then
      echo "FAILED ${descriptions[slot]}" >&2
      failure=1
    fi
  done
done

if [[ "${failure}" -ne 0 ]]; then
  exit 1
fi
echo "ALL OMNIGLOT MATRIX RUNS COMPLETE"
