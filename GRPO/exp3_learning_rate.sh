#!/usr/bin/env bash
# E3: learning-rate sweep at batch 8, 800 steps. Only lr differs.
source lib.sh; ensure_sft
for LR in 1e-5 2e-5 4e-5; do
  for s in $SEEDS; do
    run_grpo exp3 lr$LR $s runs/sft --variant grpo --prompts_per_step 8 --steps 800 --lr $LR
  done
done
python report.py exp3
