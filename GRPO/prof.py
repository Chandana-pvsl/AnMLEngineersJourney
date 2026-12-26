import statistics, time, torch
from transformers import TrainerCallback

GB = 2**30


def param_counts(model):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return dict(total_params=total, trainable_params=train)


class ProfCallback(TrainerCallback):
    """Per-optimizer-step wall time + GPU memory."""

    def __init__(self):
        self.rows = []

    def on_train_begin(self, args, state, control, **kw):
        torch.cuda.reset_peak_memory_stats()
        self.t0 = self.last = time.time()

    def on_step_end(self, args, state, control, **kw):
        now = time.time()
        free, total = torch.cuda.mem_get_info()  # whole device, incl. vLLM / other allocators
        self.rows.append(dict(
            step=state.global_step,
            sec=now - self.last,
            peak_alloc_gb=torch.cuda.max_memory_allocated() / GB,  # torch allocator peak
            device_used_gb=(total - free) / GB,                    # sampled at step end
        ))
        self.last = now

    def summary(self, params, rollout_secs):
        secs = [r["sec"] for r in self.rows[3:]] or [r["sec"] for r in self.rows]  # skip warmup
        out = dict(
            **params,
            train_total_sec=time.time() - self.t0,
            median_step_sec=statistics.median(secs),
            peak_alloc_gb=max(r["peak_alloc_gb"] for r in self.rows),
            peak_device_gb=max(r["device_used_gb"] for r in self.rows),
            gpu=torch.cuda.get_device_name(0),
            steps=self.rows,
        )
        if rollout_secs:
            out["median_rollout_sec"] = statistics.median(rollout_secs[1:] or rollout_secs)
            out["rollout_frac_of_step"] = out["median_rollout_sec"] / out["median_step_sec"]
        return out


def time_rollouts(trainer, acc):
    """Time generation+scoring per call. Wraps a private TRL method, so it may no-op."""
    fn = getattr(trainer, "_generate_and_score_completions", None)
    if fn is None:
        print("[prof] rollout timing unavailable in this TRL version (step time still logged)")
        return

    def wrapped(*a, **k):
        torch.cuda.synchronize()
        t = time.time()
        out = fn(*a, **k)
        torch.cuda.synchronize()
        acc.append(time.time() - t)
        return out

    trainer._generate_and_score_completions = wrapped
