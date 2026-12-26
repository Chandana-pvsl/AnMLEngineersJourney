# GRPO with a verifiable reward on one GPU

Qwen2.5-1.5B-Instruct on GSM8K, trained with GRPO and a rule-based reward, on a single NVIDIA RTX A6000 (48 GB). LoRA, TRL and vLLM. This repo has the training, evaluation, reporting and profiling scripts, and one script per experiment.

Blog post: <TODO: link>

## What this does

1. **SFT** warm-up so the model learns the answer format (`<TODO: SFT script name>`).
2. **GRPO** on GSM8K with a verifiable reward (`<TODO: GRPO script name>`):
   - 2.0 for a correct final answer, plus 0.5 for following the format, so the maximum is 2.5.
   - The answer is checked by an extractor, so there is no learned judge.
3. **Eval** on the full 1,319-problem GSM8K test set (accuracy, format rate, mean completion tokens).
4. **Report and profiling**: `report.py` prints a mean ± std table and saves a smoothed reward curve, `prof.py` records per-step time, rollout time, parameter counts and peak memory.

## Setup

- LoRA r=64, `beta=0` (no KL term, so no reference model), colocated vLLM at 0.3 GPU memory utilisation.
- The training budget is counted in optimizer steps, so prompts seen = steps × prompts per step / iters.
- Versions: torch 2.13.0, transformers 5.17.0, trl 1.13.0, peft 0.21.2, vllm 0.30.0. TRL warns that it supports vLLM 0.19.1 to 0.28.0, but every run completed on 0.30.0.
- Parameters: 1.62B total, 73.9M (4.6%) trainable.

## Running the experiments

Each experiment is one script, and each script ends by calling `report.py`.

```bash
bash exp0_baselines.sh               # base vs SFT only (trains SFT once)
bash exp1_batch_matched_steps.sh     # batch sweep, 800 steps each
bash exp3_learning_rate.sh           # learning rate sweep
bash exp4_variants.sh                # GRPO, Dr. GRPO, DAPO, GSPO
bash exp5_sft_ablation.sh            # start from base vs start from SFT
```

The script names keep the numbering I used while running things. The blog drops one experiment and renumbers, so the mapping is:

| Script | Blog |
|---|---|
| `exp0_baselines.sh` | E0 |
| `exp1_batch_matched_steps.sh` | E1 (batch size) |
| `exp3_learning_rate.sh` | E2 (learning rate) |
| `exp4_variants.sh` | E3 (GRPO variants) |
| `exp5_sft_ablation.sh` | E4 (does SFT help) |

## The four variants

All four are pinned through TRL's `GRPOConfig`.

| Variant | What changes |
|---|---|
| `grpo` | Per-sequence length averaging, advantage divided by the group std. |
| `dr_grpo` | Constant max-length normaliser, `scale_rewards=False`. |
| `dapo` | Token-level pooling across the batch, `epsilon_high=0.28`, truncated completions masked. Dynamic sampling is not included. |
| `gspo` | Sequence-level importance ratio, eps 3e-4 / 4e-4. |

The variants experiment uses `iters = 2` so that clip-higher and GSPO's sequence-level ratio are not inert (with one pass per batch the policy ratio is about 1).

## Output layout

```
runs/
  sft/                      merged SFT model
  exp1/b2_s0, b4_s0, b8_s0
  exp3/lr1e-5_s0, lr2e-5_s0, lr4e-5_s0
  exp4/grpo_s0, dr_grpo_s0, dapo_s0, gspo_s0
  exp5/from_base_s0, from_sft_s0
```

Each run directory (the `_s0` suffix is the seed) holds `log_history.json` (the training log) and `prof.json` (the profiler output).

## Results

Single seed (seed 0), full GSM8K test set. Three identical-config runs scored 0.704, 0.698 and 0.711, so I treat gaps under about 1.5 points as ties.

| Run | Accuracy |
|---|---|
| Base, zero-shot | 0.041 |
| SFT only | 0.484 |
| Batch 2 / 4 / 8 (800 steps) | 0.614 / 0.672 / 0.704 |
| lr 1e-5 / 2e-5 / 4e-5 (batch 8) | 0.698 / 0.694 / 0.674 |
| GRPO / Dr. GRPO / DAPO / GSPO (iters 2) | 0.625 / 0.669 / 0.676 / 0.673 |
| GRPO from base / from SFT | 0.738 / 0.711 |

Don't compare the variants numbers with the other experiments. The variants experiment uses `iters = 2` with 800 optimizer steps, so each variant saw 3,200 fresh prompts, half of what batch 8 saw.

## Compute

Median step time on the A6000: 2.9 s, 5.3 s and 10.0 s for batch 2, 4 and 8. Peak device memory is 31.6 to 31.7 GB, and the allocator peak is 28.2 to 28.5 GB.

With `iters = 2` only every second optimizer step generates rollouts, so the rollout share that `prof.py` logs (52 to 55%) double counts. The real share is about 24%.

## Limitations

- One seed per run, so small gaps are not meaningful.
- Ablations on reward shaping and group size are not run yet.
