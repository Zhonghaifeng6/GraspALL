#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="$SCRIPT_DIR/../run_python.sh"
COLLECT_EPOCH="${COLLECT_EPOCH:-1}"

for ((i=0; i<COLLECT_EPOCH; i++)); do
    echo "正在执行第 $((i + 1)) 个 epoch（总共有 $COLLECT_EPOCH 个）"
    "$RUNNER" "$SCRIPT_DIR/Sofa_Data_Collection.py" True None True False
done
