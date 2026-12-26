#!/usr/bin/env bash
# E1: batch-size sweep at MATCHED OPTIMIZER STEPS (800 each), same lr. Only batch differs.
# Prompts seen differ by design (steps * batch). Add 16 via: BATCHES="2 4 8 16" bash ...
source lib.sh; ensure_sft
BATCHES=${BATCHES:-"2 4 8"}
for B in $BATCHES; do
  for s in $SEEDS; do
    run_grpo exp1 b$B $s runs/sft --variant grpo --prompts_per_step $B --steps 800
  done
done
python report.py exp1