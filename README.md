# Arrive and Stay: Shrinking-Horizon Planning in a Latent World Model

**Planning horizon vs. replanning interval in DINO-WM on Push-T**

[Project page](https://sixtengedda.github.io/latent-world-model-planning/) · [Report (PDF)](report/team04_T12_final_report.pdf) · [Slides (PDF)](slides/team04_T12_final_slides.pdf)

Course project (Team 4, task T12 *Latent World Model*) for CSE 59358-01 *3D Machine Intelligence*, Chung-Ang University, Fall 2026,
by Sixten Sundstroem Gedda and Jorge Morín de Páiz.

<p align="center"><img src="docs/success_over_steps.png" width="560" alt="Fraction of episodes at the goal after each executed step"></p>

## Summary

[DINO-WM](https://github.com/gaoyuezhou/dino_wm) plans by imagining future DINOv2 feature maps and optimising actions with
model-predictive control. Two planner settings decide how much it relies on imagination: the horizon *H* (how far it looks
ahead) and the replanning interval *k* (how many actions it executes before it looks again). The released code ties them
together (*H* = *k* = 5). We decouple them on the pre-trained Push-T model, without retraining, and find:

1. **Replanning more often with a fixed horizon is harmful.** Success at the final step drops from {gHfiveKfiveFinal} to
   {gHfiveKoneFinal} for *k* = 1 (20 episodes). The objective scores only the state exactly *H* steps ahead, so every replan moves
   the planned arrival one step further away: the block is placed, but the agent never arrives.
2. **A shrinking horizon makes replanning every step work.** Planning with *H* = 5, 4, 3, 2, 1 (the remaining distance to the
   goal) keeps the agent at the goal: {mEqHold} of the steps after the goal step against {mBaseHold} for the baseline, on
   {mN} matched episodes and with the same compute.
3. **It does not reach the goal significantly more often.** {mEqAny} vs. {mBaseAny} at equal compute is not statistically
   significant, and more CEM iterations help both planners alike.
4. **Model error is not the bottleneck here.** Open-loop prediction error grows with rollout length but stays below the task
   tolerance on average over the horizons tested.

| Planner ({mN} episodes each) | Imagined steps | Reaches goal | At goal, last step | At goal, steps 5–10 | Planning s/episode (L4) |
|---|---|---|---|---|---|
| Baseline *H* = *k* = 5 | 10k | {mBaseAny} | {mBaseFinal} | {mBaseHold} | {mBaseTime} |
| **Shrinking horizon, *k* = 1** | 10k | {mEqAny} | {mEqFinal} | {mEqHold} | {mEqTime} |
| Baseline, 2× compute | 20k | {mBaseMoreAny} | {mBaseMoreFinal} | {mBaseMoreHold} | {mBaseMoreTime} |
| **Shrinking horizon, 2× compute** | 20k | {mKoneAny} | {mKoneFinal} | {mKoneHold} | {mKoneTime} |

Limits: a reduced experiment on one GPU (not a reproduction of the DINO-WM paper), 2D Push-T, one checkpoint; the shrinking
horizon needs the distance to the goal and rarely recovers once the goal is missed. Shrinking-horizon MPC is a standard idea
in control; the contribution here is the diagnosis and the controlled evaluation. Details are in the report.

## Baseline, checkpoint, data

| | |
|---|---|
| Baseline repository | https://github.com/gaoyuezhou/dino_wm at commit `0a9492fa12044b852ae9e001cc74604b79c8bb0c` |
| Checkpoint | official Push-T checkpoint `outputs/pusht/checkpoints/model_latest.pth` from the DINO-WM OSF project (downloaded by `exp/setup_colab.sh`) |
| Data | `pusht_noise` from the same OSF project (downloaded by `exp/setup_colab.sh`); evaluation uses the 21 validation trajectories, the probe uses 20k frames of the training split |
| Episodes | 20 start/goal pairs per seed (goal 5 world-model steps ahead), seeds 99–103. `run_planning.py` samples them deterministically from the seed and caches them as `results/targets_seed*_n20_gH5.pkl`; `results/target_ids.json` lists the validation trajectory and offset of every episode. The caches contain dataset frames and are therefore not part of the code zip. |

## Environment

Google Colab GPU runtime: the grid ran on a Tesla T4 (16 GB), the matched comparison and the last grid points on an L4 (24 GB).
Versions recorded on the Colab L4 VM of the last run on 8 Dec 2026 (full list in `results/environment.txt`, written by
`tools/envinfo.py`); the earlier VMs were created on 7-8 Dec 2026 with the same setup script, their versions were not recorded:

| | |
|---|---|
| Python | 3.13.16 (Linux, glibc 2.39) |
| PyTorch / CUDA | torch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA 13.0, NVIDIA driver 580.82.07 |
| Installed by `setup_colab.sh` | gym 0.23.1, pymunk 6.11.1, shapely 2.2.0, scikit-image 0.25.2, pygame 2.6.1, hydra-core 1.3.8, omegaconf 2.3.1, einops 0.8.2, decord 0.6.0, imageio 2.38.2, imageio-ffmpeg 0.8.2, cloudpickle 3.1.3 |
| From the Colab image | numpy 2.4.6, scipy 1.16.3, opencv-python 5.1.0.95, pillow 13.0.0 |

`setup_colab.sh` pins only `gym==0.23.1` and `pymunk<7`; the other packages are whatever pip resolved on that day (versions above).
The analysis runs locally with Python 3 + `numpy`, `scipy`, `matplotlib`; `make_strips.py` also needs `ffmpeg`.

## Contents

| Path | What |
|---|---|
| `exp/setup_colab.sh` | Setup on a Colab GPU VM: clones DINO-WM at the commit above, makes the unused PointMaze import optional, installs the packages, downloads checkpoint and data. |
| `exp/common.py` | Model/data loading + speed patches: fused scaled-dot-product attention (same causal mask), encoding of the repeated start frame only once per CEM batch, `torch.load(weights_only=False)`. |
| `exp/run_planning.py` | **Decoupled MPC** with independent `--H` (CEM horizon) and `--k` (executed actions per replan); fixed budget, no simulator access during planning, success checked after every step, identical cached start/goal pairs. `--shrink` enables the **shrinking horizon** H_t = max(5 − t, 1). Writes one JSON (per-step, per-episode outcomes) + videos. |
| `exp/pred_error.py` | Open-loop prediction error on validation trajectories (latent MSE, copy baseline, CNN-probe state error, probe floor, probe disagreement). |
| `exp/dump_targets.py` | Records which validation trajectory every evaluation episode comes from (for trajectory-level tests) and verifies it against the cached targets. |
| `exp/run_all.sh`, `exp/run_extra.sh` | The two queues that produced every result (finished JSONs are skipped, so they can be resumed). |
| `exp/analyze.py` | Generates every table, figure and number of the report from `results/*.json`. |
| `exp/make_strips.py` | Qualitative frame strips from the saved episode videos. |
| `exp/bench_wm.py` | Speed/memory benchmark of one CEM batch rollout (appendix table). |
| `tools/` | Helpers for the Colab CLI: `runner.py`/`runner_extra.py` run a queue *blocking inside the kernel* (keeps the VM alive), `watch.sh` keeps a client attached, downloads results and stops the VM at the end, `sync.sh`, `fetch.sh`, `envinfo.py`. |
| `report/`, `slides/` | Report and slides (PDF and LaTeX source; the report needs the CVPR author kit). |
| `docs/` | The project page. |
| `results/` | Raw JSON results of all runs, `target_ids.json`, `environment.txt`, a few example videos. |
| `figures/` | Generated figures, tables and `numbers.tex`. |

## Reproduce

On a Colab GPU VM (or any CUDA GPU with ≥ 8 GB):

```bash
mkdir -p /content/exp && cp exp/* /content/exp/ && cd /content/exp
bash setup_colab.sh        # ~10 min, downloads ~3.8 GB
bash run_all.sh            # grid, shrinking horizon, matched seeds, prediction error
bash run_extra.sh          # equal-compute runs, remaining grid points, paper CEM settings
# single runs:
python run_planning.py --H 5 --k 5 --out /content/results/plan_H5_k5.json            # baseline
python run_planning.py --shrink --k 1 --out /content/results/shrink_k1.json           # ours
python run_planning.py --H 5 --k 1 --out /content/results/plan_H5_k1.json            # ablation: shrink removed
python run_planning.py --shrink --k 1 --opt_steps 5 --out /content/results/ablation_shrink_k1_opt5.json  # equal compute
```

With the Colab CLI from a laptop: `colab new -s dinowm_l4 --gpu L4 && tools/sync.sh dinowm_l4 && colab exec -s dinowm_l4 --timeout 86400 -f tools/runner.py`
and, in a second terminal, `tools/watch.sh`.

### Which command produces which table / figure

Tables, plots and numbers are produced by one command from the raw results: `python exp/analyze.py --res results --fig figures`

| Report item | File written by `analyze.py` | Runs it is computed from |
|---|---|---|
| Tab. 1 (grid) | `figures/table_planning.tex` | `plan_H*_k*.json`, `shrink_k*.json`, `ablation_*.json` (seed 99) |
| Tab. 2 (matched comparison, paired tests) | `figures/table_matched.tex`, `figures/stats_matched.json` | `*_v2.json`, `ablation_shrink_k1_opt*.json`, `ablation_H5_k5_opt20.json`, `seed10?_*.json`, `target_ids.json` |
| Fig. success over steps | `figures/success_over_steps.pdf` | same as Tab. 2 + `plan_H5_k1.json`, `seed100_plan_H5_k1.json` |
| Fig. prediction error | `figures/pred_error.pdf` | `pred_error.json` (from `pred_error.py`) |
| Appendix heat map / compute figure | `figures/success_heatmap.pdf`, `figures/success_vs_time.pdf` | grid runs |
| Every number in the text | `figures/numbers.tex` (LaTeX macros) | all of the above |
| Qualitative strips | `figures/compare_ep12.png`, `figures/fail_cases.png` (by `python exp/make_strips.py --res results --fig figures`) | `results/videos/*.mp4` |
| Appendix speed/memory table | printed by `python exp/bench_wm.py` on the T4 | — |

## Differences from the original DINO-WM evaluation (all intentional, see report §4)

* H and k decoupled (original `plan.py` sets both to `goal_H`); optional shrinking horizon.
* CEM does **not** query the simulator during optimisation (original stops early when the simulator reports success).
* Fixed budget of 10 executed world-model steps (original: until all succeed); success checked after every step for every configuration.
* Reduced CEM (100 samples, top-10, 10 iterations vs. 300/30/30), 20 episodes per seed (paper: 50), fp16 autocast and fused attention to fit a small GPU. Numbers are therefore **not** a reproduction of the paper's absolute success rates.

Seeds: evaluation episodes and CEM noise use the same seed (99–103); probe seed 0. fp16 CEM is not bit-reproducible across GPU
types: re-running a configuration on another GPU changed the outcome of 1 of 20 episodes.

## Use of AI tools

An AI coding assistant (GitHub Copilot CLI) wrote most of the code in this repository and ran the experiments through the Colab CLI.
