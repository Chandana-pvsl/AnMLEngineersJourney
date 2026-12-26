#!/usr/bin/env bash
set -e
M=Qwen/Qwen2.5-1.5B-Instruct
VLLM="--vllm"   # needs: pip install vllm. Set to "" to fall back to HF generate
# rm -f results.jsonl

# # 0) untouched model, zero-shot with the same prompt/format
# python eval.py --model $M --name base_zeroshot

# # 1) SFT only
# python sft.py --model $M --out runs/sft
# python eval.py --model runs/sft --name sft_only

# 2) SFT -> GRPO, sweeping prompts per step (G=8 completions each, same 3200-prompt budget)
for B in 8; do
  python grpo.py --model runs/sft --out runs/grpo_sft_b$B --prompts_per_step $B $VLLM --total_prompts 6400
  python eval.py --model runs/grpo_sft_b$B --name sft+grpo_b$B
done

# 3) ablation: GRPO straight from the base model (no SFT)
# python grpo.py --model $M --out runs/grpo_base_b8 --prompts_per_step 8 $VLLM
# python eval.py --model runs/grpo_base_b8 --name grpo_only_b8

python report.py