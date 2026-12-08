"""Open-loop prediction error of the pretrained DINO-WM on held-out Push-T trajectories.

For each validation segment we encode the first frame, roll the world model forward with the
ground-truth actions for h = 1..max_h world-model steps (each = frameskip env steps) and compare
the predicted latent with the DINOv2 encoding of the real frame at that step.

Two error types per horizon h:
  * latent error:  MSE between predicted and real patch features
  * state error:   a small CNN probe, trained on *real* latents of the train split, maps a
                   latent to the T-block pose (x, y, angle) and agent position. We report probe
                   error on predicted latents and, as a floor, on real latents.
Reference: "copy" baseline that predicts no change (latent of the first frame).

  python pred_error.py --max_h 10 --out /content/results/pred_error.json
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

from common import DEVICE, load_world_model, load_datasets, seed_all


def state_targets(state):
    """[agent_x, agent_y, T_x, T_y, angle, ...] -> regression targets with angle as sin/cos."""
    s = state.float()
    return torch.stack([s[:, 0], s[:, 1], s[:, 2], s[:, 3], torch.sin(s[:, 4]), torch.cos(s[:, 4])], 1)


def decode_targets(y):
    ang = torch.atan2(y[:, 4], y[:, 5])
    return y[:, 0:2], y[:, 2:4], ang


def angle_diff(a, b):
    d = torch.abs(a - b) % (2 * np.pi)
    return torch.minimum(d, 2 * np.pi - d)


@torch.no_grad()
def encode_frames(wm, visual, proprio, bs=64):
    zs = []
    for i in range(0, visual.shape[0], bs):
        obs = {"visual": visual[i : i + bs, None].to(DEVICE), "proprio": proprio[i : i + bs, None].to(DEVICE)}
        zs.append(wm.encode_obs(obs)["visual"][:, 0].float())
    return torch.cat(zs)


class CNNProbe(torch.nn.Module):
    """Small non-linear probe on the full (P, 384) patch-token map -> 6 state targets."""

    def __init__(self, d=384, s=14):
        super().__init__()
        self.s = s
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(d, 128, 1), torch.nn.GELU(),
            torch.nn.Conv2d(128, 64, 3, padding=1), torch.nn.GELU(),
            torch.nn.Flatten(), torch.nn.Linear(64 * s * s, 256), torch.nn.GELU(), torch.nn.Linear(256, 6),
        )

    def forward(self, z):
        return self.net(rearrange(z.float(), "n (h w) d -> n d h w", h=self.s, w=self.s))


def fit_cnn_probe(X, Y, epochs, seed=0):
    """X: (N, P, D) fp16 on CPU, Y: (N, 6). Returns probe (eval mode), y-normalisation, held-out block err."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(X.shape[0], generator=g)
    n_va = max(500, X.shape[0] // 10)
    va, tr = perm[:n_va], perm[n_va:]
    ymu, ysd = Y[tr].mean(0), Y[tr].std(0) + 1e-6
    probe = CNNProbe(X.shape[2], int(X.shape[1] ** 0.5)).to(DEVICE)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-2)
    steps = epochs * (len(tr) // 256)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps)
    it = 0
    for ep in range(epochs):
        probe.train()
        p = tr[torch.randperm(len(tr), generator=g)]
        for i in range(0, len(p) - 255, 256):
            b = p[i : i + 256]
            loss = F.mse_loss(probe(X[b].to(DEVICE)), ((Y[b] - ymu) / ysd).to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            it += 1
    probe.eval()
    with torch.no_grad():
        pred = torch.cat([probe(X[va[i : i + 512]].to(DEVICE)).cpu() for i in range(0, len(va), 512)]) * ysd + ymu
    err = (decode_targets(pred)[1] - decode_targets(Y[va])[1]).norm(dim=1).mean().item()
    return probe, ymu.to(DEVICE), ysd.to(DEVICE), err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_h", type=int, default=10)
    ap.add_argument("--n_probe_train", type=int, default=20000, help="train-split frames for the probe")
    ap.add_argument("--probe_epochs", type=int, default=25)
    ap.add_argument("--stride", type=int, default=10, help="env-step stride between val segment starts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seed_all(args.seed)
    t_start = time.time()

    wm, cfg = load_world_model()
    _, traj = load_datasets(cfg)
    fs = cfg.frameskip
    train, val = traj["train"], traj["valid"]

    # ---- 1) probe on real latents (train split) ----
    n_traj = args.n_probe_train // 10
    X, Y = [], []
    for idx in random.sample(range(len(train)), n_traj):
        T = train.get_seq_length(idx)
        frames = sorted(random.sample(range(T), min(10, T)))
        obs, _, state, _ = train.get_frames(idx, frames)
        X.append(encode_frames(wm, obs["visual"], obs["proprio"]).half().cpu())
        Y.append(state_targets(state).cpu())
    X, Y = torch.cat(X), torch.cat(Y)
    print(f"encoded {len(X)} probe frames ({time.time()-t_start:.0f}s)", flush=True)
    cnn, ymu, ysd, probe_err = fit_cnn_probe(X, Y, args.probe_epochs)
    print(f"CNN probe held-out block pos err={probe_err:.1f}px ({time.time()-t_start:.0f}s)", flush=True)
    del X, Y

    class _P:
        @torch.no_grad()
        def predict(self, z):
            return cnn(z) * ysd + ymu

    probe = _P()

    # ---- 2) open-loop rollouts on validation segments ----
    L = fs * args.max_h
    lat_err, copy_err = [], []
    pos_pred, pos_real, ang_pred, ang_real, agent_pred, pos_dis = [], [], [], [], [], []
    for idx in range(len(val)):
        T = val.get_seq_length(idx)
        for s0 in range(0, T - L - 1, args.stride):
            frames = list(range(s0, s0 + L + 1, fs))  # max_h + 1 frames
            obs, _, state, _ = val.get_frames(idx, frames)
            act = val.actions[idx, s0 : s0 + L]  # normalized, (L, 2)
            act = rearrange(act, "(t f) d -> 1 t (f d)", f=fs).to(DEVICE)
            obs0 = {"visual": obs["visual"][None, :1].to(DEVICE), "proprio": obs["proprio"][None, :1].to(DEVICE)}
            with torch.no_grad():
                z_pred, _ = wm.rollout(obs_0=obs0, act=act)
            zp = z_pred["visual"][0, 1 : args.max_h + 1].float()  # (max_h, P, D)
            zr = encode_frames(wm, obs["visual"], obs["proprio"])  # (max_h+1, P, D)
            lat_err.append(((zp - zr[1:]) ** 2).mean(dim=(1, 2)).cpu())
            copy_err.append(((zr[:1] - zr[1:]) ** 2).mean(dim=(1, 2)).cpu())

            gt_agent, gt_pos, gt_ang = state[1:, 0:2].to(DEVICE), state[1:, 2:4].to(DEVICE), state[1:, 4].to(DEVICE)
            a_p, p_p, an_p = decode_targets(probe.predict(zp))
            _, p_r, an_r = decode_targets(probe.predict(zr[1:]))
            pos_pred.append((p_p - gt_pos).norm(dim=1).cpu())
            pos_dis.append((p_p - p_r).norm(dim=1).cpu())
            pos_real.append((p_r - gt_pos).norm(dim=1).cpu())
            ang_pred.append(angle_diff(an_p, gt_ang).cpu())
            ang_real.append(angle_diff(an_r, gt_ang).cpu())
            agent_pred.append((a_p - gt_agent).norm(dim=1).cpu())

    def stats(lst):
        a = torch.stack(lst).numpy()
        return {"mean": a.mean(0).tolist(), "sem": (a.std(0) / np.sqrt(a.shape[0])).tolist()}

    res = {
        "config": vars(args),
        "n_segments": len(lat_err),
        "probe": "cnn",
        "probe_heldout_block_pos_err_px": probe_err,
        "h": list(range(1, args.max_h + 1)),
        "latent_mse": stats(lat_err),
        "latent_mse_copy_baseline": stats(copy_err),
        "block_pos_err_px_pred": stats(pos_pred),
        "block_pos_err_px_probe_floor": stats(pos_real),
        "block_ang_err_rad_pred": stats(ang_pred),
        "block_ang_err_rad_probe_floor": stats(ang_real),
        "agent_pos_err_px_pred": stats(agent_pred),
        "block_pos_disagreement_px": stats(pos_dis),
        "wall_time_s": time.time() - t_start,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f)
    print(json.dumps({k: res[k] for k in ["n_segments", "wall_time_s"]}))
    for h in range(args.max_h):
        print(f"h={h+1:2d} lat={res['latent_mse']['mean'][h]:.4f} copy={res['latent_mse_copy_baseline']['mean'][h]:.4f} "
              f"pos={res['block_pos_err_px_pred']['mean'][h]:.1f}px (floor {res['block_pos_err_px_probe_floor']['mean'][h]:.1f}) "
              f"ang={np.degrees(res['block_ang_err_rad_pred']['mean'][h]):.1f}deg "
              f"disagree={res['block_pos_disagreement_px']['mean'][h]:.1f}px")


if __name__ == "__main__":
    main()
