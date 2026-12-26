#!/usr/bin/env bash
# E4: algorithm variants. Everything is identical across variants (init, batch 8, 800 steps,
# iters 2, lr 1e-5, seeds, data order); only the variant's own settings differ.
# iters=2 is shared by ALL variants so clipping/IS-level are active for every one of them.
source lib.sh; ensure_sft
for V in grpo dr_grpo dapo gspo; do
  for s in $SEEDS; do
    run_grpo exp4 $V $s runs/sft --variant $V --prompts_per_step 8 --steps 800 --iters 2
  done
done
python report.py exp4
