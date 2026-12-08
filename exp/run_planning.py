"""Closed-loop MPC planning on Push-T with decoupled planning horizon (H) and replanning interval (k).

The original DINO-WM code ties H, k and the goal distance together (plan.py sets
sub_planner.horizon = n_taken_actions = goal_H) and lets CEM peek at the simulator to stop
early. Here:
  * H (CEM horizon) and k (actions executed before replanning) are independent, k <= H.
  * All configs share the same init/goal pairs (cached to disk) and the same execution
    budget (number of world-model steps actually executed in the simulator).
  * The planner never sees simulator state (evaluator=None), and success is checked after
    every executed world-model step for every config, so k does not change how often we look.

Example:
  python run_planning.py --H 5 --k 5 --n_evals 50 --budget 10 --out /content/results/plan_H5_k5.json
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
import torch
from einops import rearrange

from common import (
    DEVICE,
    load_world_model,
    load_datasets,
    make_preprocessor,
    make_envs,
    seed_all,
)
from planning.cem import CEMPlanner
from planning.objectives import create_objective_fn
from plan import DummyWandbRun


def sample_targets(dset, preprocessor, envs, n_evals, goal_H, frameskip, seed):
    """Same procedure as PlanWorkspace.prepare_targets(goal_source='dset')."""
    import random

    seed_all(seed)
    traj_len = frameskip * goal_H + 1
    valid_ids = [i for i in range(len(dset)) if dset.get_seq_length(i) >= traj_len]
    states, actions, env_info = [], [], []
    for _ in range(n_evals):
        tid = random.choice(valid_ids)
        obs, act, state, e_info = dset[tid]
        offset = random.randint(0, obs["visual"].shape[0] - traj_len)
        states.append(state.numpy()[offset : offset + traj_len])
        actions.append(act[offset : offset + frameskip * goal_H])
        env_info.append(e_info)
    eval_seeds = [seed * n + 1 for n in range(n_evals)]
    envs.update_env(env_info)
    init_state = np.array([s[0] for s in states])
    exec_actions = preprocessor.denormalize_actions(torch.stack(actions)).numpy()
    rollout_obses, rollout_states = envs.rollout(eval_seeds, init_state, exec_actions)
    return {
        "obs_0": {k: v[:, :1] for k, v in rollout_obses.items()},
        "obs_g": {k: v[:, -1:] for k, v in rollout_obses.items()},
        "state_0": init_state,
        "state_g": rollout_states[:, -1],
        "env_info": env_info,
        "eval_seeds": eval_seeds,
        "gt_actions": rearrange(torch.stack(actions), "b (t f) d -> b t (f d)", f=frameskip),
    }


def block_errors(state_g, state):
    """Position error of the T block (px) and its angle error (rad)."""
    pos = np.linalg.norm(state_g[:, 2:4] - state[:, 2:4], axis=1)
    ang = np.abs(state_g[:, 4] - state[:, 4])
    ang = np.minimum(ang, 2 * np.pi - ang)
    return pos, ang


@torch.no_grad()
def latent_err(wm, preprocessor, obs_a, obs_b):
    za = wm.encode_obs({k: v.to(DEVICE) for k, v in preprocessor.transform_obs(obs_a).items()})
    zb = wm.encode_obs({k: v.to(DEVICE) for k, v in preprocessor.transform_obs(obs_b).items()})
    return ((za["visual"] - zb["visual"]) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--H", type=int, default=5, help="planning horizon (world-model steps)")
    p.add_argument("--k", type=int, default=5, help="actions executed before replanning")
    p.add_argument("--budget", type=int, default=10, help="executed world-model steps per episode")
    p.add_argument("--goal_H", type=int, default=5)
    p.add_argument("--n_evals", type=int, default=20)
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--num_samples", type=int, default=100)
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--opt_steps", type=int, default=10)
    p.add_argument("--fp32", action="store_true", help="disable fp16 autocast of the world model")
    p.add_argument("--n_videos", type=int, default=20)
    p.add_argument("--shrink", action="store_true",
                   help="shrinking horizon: H_t = max(goal_H - executed, 1), so the imagined rollout always ends at the goal distance")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    assert 1 <= args.k <= args.H, "k must be in [1, H]"
    if args.shrink:
        args.H = args.goal_H

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    wm, cfg = load_world_model()
    _, traj = load_datasets(cfg)
    dset = traj["valid"]
    pre = make_preprocessor(dset)
    fs = cfg.frameskip
    envs = make_envs(cfg, args.n_evals)

    tgt_path = os.path.join(
        os.path.dirname(args.out), f"targets_seed{args.seed}_n{args.n_evals}_gH{args.goal_H}.pkl"
    )
    if os.path.exists(tgt_path):
        with open(tgt_path, "rb") as f:
            tgt = pickle.load(f)
        envs.update_env(tgt["env_info"])
    else:
        tgt = sample_targets(dset, pre, envs, args.n_evals, args.goal_H, fs, args.seed)
        with open(tgt_path, "wb") as f:
            pickle.dump(tgt, f)

    seed_all(args.seed)  # identical CEM noise stream start for every config
    cem = CEMPlanner(
        horizon=args.H, topk=args.topk, num_samples=args.num_samples, var_scale=1,
        opt_steps=args.opt_steps, eval_every=1, wm=wm, action_dim=dset.action_dim * fs,
        objective_fn=create_objective_fn(alpha=1, base=2, mode="last"), preprocessor=pre,
        evaluator=None, wandb_run=DummyWandbRun(), log_filename=None,
    )

    n = args.n_evals
    seeds = tgt["eval_seeds"]
    state_g = tgt["state_g"]
    cur_obs = {k: v.copy() for k, v in tgt["obs_0"].items()}
    cur_state = tgt["state_0"].copy()
    memo = None
    executed = 0
    success_curve, pos_curve, ang_curve, agent_curve = [], [], [], []  # after each executed WM step
    chunk_latent_err = []  # model error on the executed chunk: predicted vs real latent
    plan_times = []
    horizons = []
    frames = [[] for _ in range(min(args.n_videos, n))]
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()

    while executed < args.budget:
        H_t = max(args.goal_H - executed, 1) if args.shrink else args.H
        cem.horizon = H_t
        if memo is not None:
            memo = memo[:, :H_t]
        horizons.append(H_t)
        n_take = min(args.k, H_t, args.budget - executed)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.float16, enabled=not args.fp32):
            actions, _ = cem.plan(obs_0=cur_obs, obs_g=tgt["obs_g"], actions=memo)
        torch.cuda.synchronize()
        plan_times.append(time.time() - t0)
        actions = actions.detach().float()
        taken = actions[:, :n_take]
        memo = actions[:, n_take:] if n_take < actions.shape[1] else None

        exec_act = pre.denormalize_actions(
            rearrange(taken.cpu(), "b t (f d) -> b (t f) d", f=fs)
        ).numpy()
        e_obses, e_states = envs.rollout(seeds, cur_state, exec_act)

        # world-model prediction of the executed chunk vs the encoding of what really happened
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=not args.fp32):
            t_obs = {k: v.to(DEVICE) for k, v in pre.transform_obs(cur_obs).items()}
            z_pred, _ = wm.rollout(obs_0=t_obs, act=taken)
            real = {k: v[:, fs::fs] for k, v in e_obses.items()}
            z_real = wm.encode_obs({k: v.to(DEVICE) for k, v in pre.transform_obs(real).items()})
            err = ((z_pred["visual"][:, 1 : n_take + 1].float() - z_real["visual"].float()) ** 2)
            chunk_latent_err.append(err.mean(dim=(2, 3)).cpu().numpy().tolist())  # (n, n_take)

        for j in range(1, n_take + 1):
            s = e_states[:, j * fs]
            succ = np.array([bool(r) for r in envs.eval_state(state_g, s)["success"]])
            pos, ang = block_errors(state_g, s)
            success_curve.append(succ)
            pos_curve.append(pos)
            ang_curve.append(ang)
            agent_curve.append(np.linalg.norm(state_g[:, 0:2] - s[:, 0:2], axis=1))
        for i in range(len(frames)):
            frames[i].extend(list(e_obses["visual"][i][1:]))

        cur_obs = {k: v[:, -1:] for k, v in e_obses.items()}
        cur_state = e_states[:, -1]
        executed += n_take
        print(f"[H={args.H} k={args.k}] executed {executed}/{args.budget} "
              f"succ_now={success_curve[-1].mean():.2f} plan_time={plan_times[-1]:.1f}s", flush=True)

    S = np.stack(success_curve)  # (budget, n)
    ever = S.any(axis=0)
    first = np.where(ever, S.argmax(axis=0) + 1, -1)
    res = {
        "config": vars(args),
        "n_plan_calls": len(plan_times),
        "horizons": horizons,
        "plan_time_total_s": float(sum(plan_times)),
        "plan_time_per_call_s": float(np.mean(plan_times)),
        "wall_time_s": time.time() - t_start,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
        "gpu": torch.cuda.get_device_name(0),
        "success_rate_any": float(ever.mean()),
        "success_rate_final": float(S[-1].mean()),
        "success_rate_at_goalH": float(S[: args.goal_H].any(axis=0).mean()),
        "success_curve": S.mean(axis=1).tolist(),
        "success_steps": S.astype(int).tolist(),  # (budget, n) per-step, per-episode success
        "first_success_step": first.tolist(),
        "final_block_pos_err": np.stack(pos_curve)[-1].tolist(),
        "final_block_ang_err": np.stack(ang_curve)[-1].tolist(),
        "pos_err_curve": np.stack(pos_curve).mean(axis=1).tolist(),
        "block_pos_err_steps": np.stack(pos_curve).tolist(),  # (budget, n)
        "block_ang_err_steps": np.stack(ang_curve).tolist(),
        "agent_pos_err_steps": np.stack(agent_curve).tolist(),
        "chunk_latent_err": chunk_latent_err,
        "per_episode_success_any": ever.tolist(),
    }
    with open(args.out, "w") as f:
        json.dump(res, f)
    if frames:
        import imageio

        vid_dir = args.out.replace(".json", "_videos")
        os.makedirs(vid_dir, exist_ok=True)
        g = tgt["obs_g"]["visual"]
        for i, fr in enumerate(frames):
            tag = "succ" if ever[i] else "fail"
            out = [np.concatenate([x, g[i, 0]], axis=1) for x in fr]  # left: current, right: goal
            imageio.mimsave(os.path.join(vid_dir, f"ep{i:02d}_{tag}.mp4"), out, fps=10)
    print(json.dumps({k: res[k] for k in ["success_rate_any", "success_rate_final", "plan_time_total_s", "peak_vram_gb"]}))
    envs.close()


if __name__ == "__main__":
    main()
