#!/usr/bin/env bash
# Train species experiments with three seeds each.
#
# bash scripts/run_species_experiments.sh EXP-003 EXP-004
#
# Run from the repository root with the virtual environment active.
# A repeated run resumes unfinished work and skips finished work.

set -euo pipefail

test "$#" -gt 0 || { echo "Name at least one experiment"; exit 1; }

for name in "$@"; do
    config="configs/training_exp${name#EXP-}.json"
    test -f "$config" || { echo "Missing configuration: $config"; exit 1; }
done

export PYTHONPATH=src:.
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8

ROOT="data/experiments/species"
mkdir -p "$ROOT"

exec 9> "$ROOT/.experiments.lock"
flock -n 9 || { echo "Species experiments are already running"; exit 1; }

for seed in 42 43 44; do
    for name in "$@"; do
        config="configs/training_exp${name#EXP-}.json"

        echo "RUN | $(date --iso-8601=seconds) | $name | seed $seed | commit $(git rev-parse HEAD)"

        python -u scripts/train_species.py \
            --config "$config" \
            --seed "$seed" \
            --output-dir "$ROOT/seed-$seed"
    done
done

echo "SPECIES EXPERIMENTS COMPLETE"
