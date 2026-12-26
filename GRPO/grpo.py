"""GRPO with verifiable rewards (GSM8K).

Budget is defined in OPTIMIZER STEPS (--steps), not prompts, so runs with different
batch sizes can be compared at matched step counts. Each rollout batch holds
`prompts_per_step` prompts x `num_generations` completions and is used for `iters`
optimizer steps, so prompts seen = steps * prompts_per_step / iters.
"""
import argparse, json, torch
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer
from common import build, correctness_reward, format_reward
from prof import ProfCallback, param_counts, time_rollouts

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)                    # base HF id or merged SFT dir
p.add_argument("--out", required=True)
p.add_argument("--variant", choices=["grpo", "dr_grpo", "dapo", "gspo"], default="grpo")
p.add_argument("--prompts_per_step", type=int, default=8)   # "batch size"
p.add_argument("--num_generations", type=int, default=8)    # group size G
p.add_argument("--steps", type=int, default=400)            # optimizer steps
p.add_argument("--iters", type=int, default=1)              # optimizer passes per rollout batch
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--max_completion_length", type=int, default=256)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--vllm", action="store_true")
a = p.parse_args()

MICRO_PROMPTS = 2  # prompts per micro-batch -> 16 sequences; lower if OOM
assert a.prompts_per_step % MICRO_PROMPTS == 0
micro = MICRO_PROMPTS * a.num_generations
accum = a.prompts_per_step // MICRO_PROMPTS

# Every algorithm-relevant knob is pinned explicitly so variants differ ONLY in VARIANTS
# below and nothing depends on the installed TRL version's defaults.
BASE = dict(
    loss_type="grpo",
    scale_rewards=True,                    # group-std scaling
    epsilon=0.2,
    importance_sampling_level="token",
    mask_truncated_completions=False,
)
VARIANTS = {
    "grpo": {},
    "dr_grpo": dict(loss_type="dr_grpo", scale_rewards=False),
    "dapo": dict(loss_type="dapo", epsilon_high=0.28, mask_truncated_completions=True),
    "gspo": dict(importance_sampling_level="sequence", epsilon=3e-4, epsilon_high=4e-4),
}
algo = {**BASE, **VARIANTS[a.variant]}
print("variant:", a.variant, algo)
print(f"prompts seen ~ {a.steps * a.prompts_per_step // a.iters}")

ds = build("train").remove_columns("completion").shuffle(seed=a.seed)

kw = {}
if a.vllm:
    kw = dict(use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.3)

cfg = GRPOConfig(
    output_dir=a.out + "_ckpt",
    per_device_train_batch_size=micro,
    gradient_accumulation_steps=accum,
    num_generations=a.num_generations,
    max_completion_length=a.max_completion_length,
    temperature=1.0,
    num_iterations=a.iters,
    beta=0.0,                               # no KL -> no reference model
    learning_rate=a.lr,
    lr_scheduler_type="constant_with_warmup",
    warmup_steps=5,
    max_steps=a.steps,
    seed=a.seed,
    data_seed=a.seed,
    bf16=True,
    gradient_checkpointing=True,
    model_init_kwargs=dict(torch_dtype=torch.bfloat16, attn_implementation="sdpa"),
    logging_steps=5,
    save_strategy="no",
    report_to="none",
    **algo,
    **kw,
)
trainer = GRPOTrainer(
    model=a.model,
    reward_funcs=[correctness_reward, format_reward],
    args=cfg,
    train_dataset=ds,
    peft_config=LoraConfig(r=64, lora_alpha=128, target_modules="all-linear",
                           task_type="CAUSAL_LM"),
)
prof, rollout_secs = ProfCallback(), []
trainer.add_callback(prof)
time_rollouts(trainer, rollout_secs)
trainer.train()
trainer.save_model(a.out)  # LoRA adapter; eval.py resolves the base from adapter_config
json.dump(prof.summary(param_counts(trainer.model), rollout_secs),
          open(a.out + "/prof.json", "w"))
json.dump(trainer.state.log_history, open(a.out + "/log_history.json", "w"))
