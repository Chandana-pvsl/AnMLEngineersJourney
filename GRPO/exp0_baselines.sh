#!/usr/bin/env bash
# E0: untouched model vs SFT only. No RL.
source lib.sh
python eval.py --model $M --name base_zeroshot_s0 --out results/exp0.jsonl
ensure_sft
python eval.py --model runs/sft --name sft_only_s0 --out results/exp0.jsonl
python report.py exp0
