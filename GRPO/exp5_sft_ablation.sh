#!/usr/bin/env bash
# E5: does SFT help GRPO? Same GRPO config, different init (base vs SFT).
source lib.sh; ensure_sft
for s in $SEEDS; do
  run_grpo exp5 from_base $s $M      --variant grpo --prompts_per_step 8 --steps 800
  run_grpo exp5 from_sft  $s runs/sft --variant grpo --prompts_per_step 8 --steps 800
done
python report.py exp5
