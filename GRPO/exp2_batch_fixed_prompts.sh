#!/usr/bin/env bash
# E2: batch-size sweep at a FIXED PROMPT BUDGET (3200 prompts), same lr.
# Bigger batch => fewer optimizer steps. This is the original (step-confounded) design,
# kept as its own experiment for contrast with E1.
source lib.sh; ensure_sft
BATCHES=${BATCHES:-"2 4 8"}
for B in $BATCHES; do
  for s in $SEEDS; do
    run_grpo exp2 b$B $s runs/sft --variant grpo --prompts_per_step $B --steps $((3200 / B))
  done
done
python report.py exp2