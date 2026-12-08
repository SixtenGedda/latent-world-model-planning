"""Replay the start/goal sampling of run_planning.py and record which validation trajectory (and offset) each
evaluation episode comes from. Episodes cut from the same trajectory are not independent, so analyze.py uses
these ids to repeat the paired tests with one value per trajectory.

  python dump_targets.py --seeds 99 100 101 102 103
"""
import argparse
import json
import os
import pickle
import random

import numpy as np

from common import load_world_model, load_datasets, seed_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[99, 100, 101, 102, 103])
    ap.add_argument("--n_evals", type=int, default=20)
    ap.add_argument("--goal_H", type=int, default=5)
    ap.add_argument("--res", default="/content/results")
    a = ap.parse_args()
    _, cfg = load_world_model()
    _, traj = load_datasets(cfg)
    dset = traj["valid"]
    traj_len = cfg.frameskip * a.goal_H + 1
    out = {"n_valid_trajectories": len(dset)}
    for seed in a.seeds:
        # identical RNG consumption to run_planning.sample_targets
        seed_all(seed)
        valid_ids = [i for i in range(len(dset)) if dset.get_seq_length(i) >= traj_len]
        tids, offs, s0 = [], [], []
        for _ in range(a.n_evals):
            tid = random.choice(valid_ids)
            obs, act, state, e_info = dset[tid]
            offset = random.randint(0, obs["visual"].shape[0] - traj_len)
            tids.append(int(tid))
            offs.append(int(offset))
            s0.append(state.numpy()[offset])
        p = os.path.join(a.res, f"targets_seed{seed}_n{a.n_evals}_gH{a.goal_H}.pkl")
        ok = None
        if os.path.exists(p):
            with open(p, "rb") as f:
                ok = bool(np.allclose(pickle.load(f)["state_0"], np.array(s0)))
        out[str(seed)] = {"traj_id": tids, "offset": offs, "matches_cached_targets": ok}
        print(f"seed {seed}: traj ids {tids} matches cached targets: {ok}", flush=True)
    with open(os.path.join(a.res, "target_ids.json"), "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
