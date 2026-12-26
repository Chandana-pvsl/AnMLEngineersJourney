# Shared helpers. Source from each experiment script.
set -e
M=${M:-Qwen/Qwen2.5-1.5B-Instruct}
VLLM=${VLLM---vllm}            # export VLLM="" to fall back to HF generate
SEEDS=${SEEDS:-"0"}
mkdir -p results runs

ensure_sft() { [ -d runs/sft ] || python sft.py --model $M --out runs/sft; }

# run_grpo EXP TAG SEED INIT [grpo.py args...]  -> train (skipped if done) then eval
run_grpo() {
  local exp=$1 tag=$2 seed=$3 init=$4; shift 4
  local out=runs/$exp/${tag}_s$seed
  [ -f $out/adapter_config.json ] || python grpo.py --model $init --out $out --seed $seed $VLLM "$@"
  python eval.py --model $out --name ${tag}_s$seed --out results/$exp.jsonl
}
