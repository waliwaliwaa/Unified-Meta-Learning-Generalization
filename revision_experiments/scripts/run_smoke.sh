#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

cd "${ROOT}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

"${PYTHON_BIN}" -m unittest discover -s tests -v
"${PYTHON_BIN}" experiments/hierarchical_gaussian.py \
  --steps 20 \
  --measure-every 5 \
  --mc-samples 32 \
  --output-dir runs/smoke
