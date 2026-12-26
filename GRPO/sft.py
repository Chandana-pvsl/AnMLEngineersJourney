import argparse, torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer
from common import build

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--out", default="runs/sft")
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--lr", type=float, default=1e-4)
a = p.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(
    a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
)

cfg = SFTConfig(
    output_dir=a.out + "_ckpt",
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,  # effective 32
    learning_rate=a.lr,
    num_train_epochs=a.epochs,
    lr_scheduler_type="cosine",
    warmup_steps=20,  # ~5% of the ~466 steps (2 epochs, effective batch 32)
    bf16=True,
    gradient_checkpointing=True,
    logging_steps=10,
    save_strategy="no",
    max_length=768,
    report_to="none",
)
trainer = SFTTrainer(
    model=model,
    args=cfg,
    train_dataset=build("train"),  # prompt/completion -> loss on completion only
    processing_class=tok,
    peft_config=LoraConfig(r=64, lora_alpha=128, target_modules="all-linear",
                           task_type="CAUSAL_LM"),
)
trainer.train()

# merge so GRPO can start from a plain checkpoint and add a fresh LoRA
merged = trainer.model.merge_and_unload()
merged.save_pretrained(a.out)
tok.save_pretrained(a.out)
