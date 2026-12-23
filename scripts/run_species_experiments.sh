#!/usr/bin/env bash
# Train EXP-003 and EXP-004 with three seeds each.
#
# Run from the repository root with the virtual environment active.
# A repeated run resumes unfinished work and skips finished work.

set -euo pipefail

export PYTHONPATH=src:.
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8

ROOT="data/experiments/species"
mkdir -p "$ROOT"

exec 9> "$ROOT/.experiments.lock"
flock -n 9 || { echo "Species experiments are already running"; exit 1; }

for seed in 42 43 44; do
    for item in "EXP-003 configs/training_exp003.json" \
                "EXP-004 configs/training_exp004.json"; do
        read -r name config <<< "$item"

        echo "RUN | $(date --iso-8601=seconds) | $name | seed $seed | commit $(git rev-parse HEAD)"

        python -u scripts/train_species.py \
            --config "$config" \
            --seed "$seed" \
            --output-dir "$ROOT/seed-$seed"
    done
done

echo "SPECIES EXPERIMENTS COMPLETE"
