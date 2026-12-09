#!/usr/bin/env bash
set -euo pipefail

SEEDS="${SEEDS:-1000-1099}"
LAYOUT="originalClassic"
GHOST="mixed"
SEARCH_DEADLINE_MS="10"
MAX_NODES="4500"
STALL_LIMIT="150"
OUT_DIR="results/paper2"

mkdir -p "${OUT_DIR}"

PYTHON_BIN=".venv/bin/python"
if [ ! -x "${PYTHON_BIN}" ]; then
  PYTHON_BIN="python3"
fi

echo "================================================================"
echo "MULAI BENCHMARK ONLINE API | Layout=${LAYOUT} | Ghost=${GHOST}"
echo "Seeds=${SEEDS} | Search=${SEARCH_DEADLINE_MS}ms / ${MAX_NODES} nodes | Stall=${STALL_LIMIT}"
echo "================================================================"

echo "[1/4] TB-JEV (tanpa --use-probabilities / choice)"
"${PYTHON_BIN}" benchmarks/run_eval.py \
  --router jev \
  --layout "${LAYOUT}" \
  --ghost "${GHOST}" \
  --seeds "${SEEDS}" \
  --search-deadline-ms "${SEARCH_DEADLINE_MS}" \
  --max-nodes "${MAX_NODES}" \
  --stall-limit "${STALL_LIMIT}" \
  --out "${OUT_DIR}/original_mixed_tb_jev_choice.jsonl"

echo "[2/4] TB-JEV (dengan --use-probabilities)"
"${PYTHON_BIN}" benchmarks/run_eval.py \
  --router jev \
  --layout "${LAYOUT}" \
  --ghost "${GHOST}" \
  --seeds "${SEEDS}" \
  --search-deadline-ms "${SEARCH_DEADLINE_MS}" \
  --max-nodes "${MAX_NODES}" \
  --stall-limit "${STALL_LIMIT}" \
  --use-probabilities \
  --out "${OUT_DIR}/original_mixed_tb_jev_probs.jsonl"

echo "[3/4] TB-GD1 (tanpa --use-probabilities / choice)"
"${PYTHON_BIN}" benchmarks/run_eval.py \
  --router gd1 \
  --layout "${LAYOUT}" \
  --ghost "${GHOST}" \
  --seeds "${SEEDS}" \
  --search-deadline-ms "${SEARCH_DEADLINE_MS}" \
  --max-nodes "${MAX_NODES}" \
  --stall-limit "${STALL_LIMIT}" \
  --out "${OUT_DIR}/original_mixed_tb_gd1_choice.jsonl"

echo "[4/4] TB-GD1 (dengan --use-probabilities)"
"${PYTHON_BIN}" benchmarks/run_eval.py \
  --router gd1 \
  --layout "${LAYOUT}" \
  --ghost "${GHOST}" \
  --seeds "${SEEDS}" \
  --search-deadline-ms "${SEARCH_DEADLINE_MS}" \
  --max-nodes "${MAX_NODES}" \
  --stall-limit "${STALL_LIMIT}" \
  --use-probabilities \
  --out "${OUT_DIR}/original_mixed_tb_gd1_probs.jsonl"

echo "================================================================"
echo "SELESAI 4 RUN API ONLINE — MENJALANKAN ANALISIS STATISTIK"
echo "================================================================"
"${PYTHON_BIN}" benchmarks/analyze_results.py \
  "${OUT_DIR}/original_mixed_tb_jev_choice.jsonl" \
  "${OUT_DIR}/original_mixed_tb_jev_probs.jsonl" \
  "${OUT_DIR}/original_mixed_tb_gd1_choice.jsonl" \
  "${OUT_DIR}/original_mixed_tb_gd1_probs.jsonl" \
  --baseline original_mixed_tb_jev_choice
