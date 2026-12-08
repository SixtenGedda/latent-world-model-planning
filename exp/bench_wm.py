"""Benchmark one CEM-sized world-model rollout: original attention vs fused SDPA, fp32 vs fp16."""
import time

import torch

from common import DEVICE, enable_dedup_encode, enable_fast_attention, load_world_model

wm, cfg = load_world_model()
import sys
B, H = int(sys.argv[1]) if len(sys.argv) > 1 else 100, 5
obs = {
    "visual": torch.rand(1, 1, 3, 224, 224, device=DEVICE).expand(B, -1, -1, -1, -1).contiguous(),
    "proprio": torch.randn(1, 1, 4, device=DEVICE).expand(B, -1, -1).contiguous(),
}
act = torch.randn(B, H, 10, device=DEVICE)


def run(fast, fp16, dedup=True, reps=3):
    enable_fast_attention(fast)
    enable_dedup_encode(dedup)
    torch.manual_seed(0)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
        z, _ = wm.rollout(obs_0=obs, act=act)  # warmup
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        for _ in range(reps):
            z, _ = wm.rollout(obs_0=obs, act=act)
        torch.cuda.synchronize()
    return z["visual"].float(), (time.time() - t) / reps, torch.cuda.max_memory_allocated() / 1e9


ref, t_ref, m_ref = run(False, False, dedup=False, reps=1)
print(f"orig fp32: {t_ref:.2f}s  {m_ref:.1f}GB")
for fast, fp16, dedup in [(False, False, True), (True, False, True), (True, True, True)]:
    z, t, m = run(fast, fp16, dedup)
    rel = ((z - ref).norm() / ref.norm()).item()
    print(f"fast={fast} fp16={fp16} dedup={dedup}: {t:.2f}s  {m:.1f}GB  rel_err_vs_orig={rel:.2e}")
