#!/usr/bin/env bash
# Train and evaluate EXP-001 and EXP-002 with additional seeds.
#
# Run from the repository root with the virtual environment active.
# A repeated run resumes unfinished work and skips finished work.

set -euo pipefail

export PYTHONPATH=src:.
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8

ROOT="data/experiments/seeds"
mkdir -p "$ROOT"

exec 9> "$ROOT/.replicates.lock"
flock -n 9 || { echo "Seed replication is already running"; exit 1; }

for seed in 43 44; do
    for item in "EXP-001 configs/training.json" \
                "EXP-002 configs/training_exp002.json"; do
        read -r name config <<< "$item"
        output="$ROOT/seed-$seed"

        echo "RUN | $(date --iso-8601=seconds) | $name | seed $seed | commit $(git rev-parse HEAD)"

        python -u scripts/train.py \
            --config "$config" \
            --seed "$seed" \
            --output-dir "$output"

        if [ ! -d "$output/$name/evaluation" ]; then
            python scripts/evaluate_validation.py \
                --experiment "$output/$name"
        fi
    done
done

echo "SEED REPLICATION COMPLETE"
