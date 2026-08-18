#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-${PMLR_DATA_ROOT:-./data}/fc100/huggingface}"
mkdir -p "${ROOT}"

download_and_verify() {
  local split="$1"
  local filename="$2"
  local expected_sha256="$3"
  local url="https://huggingface.co/datasets/uoft-cs/cifar100/resolve/main/cifar100/${filename}"
  local partial="${ROOT}/${filename}.part"
  local final="${ROOT}/${filename}"

  if [[ -f "${final}" ]]; then
    echo "${expected_sha256}  ${final}" | sha256sum --check -
    return
  fi
  local attempt=1
  while ! curl \
    --location \
    --fail \
    --retry 10 \
    --retry-connrefused \
    --retry-delay 2 \
    --continue-at - \
    --output "${partial}" \
    "${url}"; do
    if [[ "${attempt}" -ge 50 ]]; then
      echo "download failed after ${attempt} resumable attempts: ${url}" >&2
      return 1
    fi
    echo "transfer interrupted; resuming attempt ${attempt}/50" >&2
    attempt=$((attempt + 1))
    sleep 2
  done
  echo "${expected_sha256}  ${partial}" | sha256sum --check -
  mv "${partial}" "${final}"
  echo "${split} ready: ${final}"
}

download_and_verify \
  train \
  train-00000-of-00001.parquet \
  694865d6b990e234804f01268586c41e88bcbbb75e20858432c05ad4081aca23
download_and_verify \
  test \
  test-00000-of-00001.parquet \
  98776c529bb146a9c791229df74a5cf076be9b43d82dbbd334b6a7788d73dc68
