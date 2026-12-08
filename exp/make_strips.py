"""Qualitative frame strips for the report/slides from the saved episode videos (left half = rollout, right half = goal).

  python exp/make_strips.py --res results --fig figures      # needs ffmpeg on the PATH
"""
import argparse
import glob
import os
import subprocess

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def frames(res, run, ep):
    # layout of the experiment output (results/<run>_videos/) or of the code zip (results/videos/)
    f = glob.glob(os.path.join(res, f"{run}_videos", f"ep{ep:02d}_*.mp4")) + \
        glob.glob(os.path.join(res, "videos", f"{run}_ep{ep:02d}_*.mp4"))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f[0], "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 224, 448, 3)  # 5 env frames per world-model step


def strip(res, out, rows, steps, cell=(1.55, 1.75), fs=8):
    """rows: list of (label, run, episode); one column per executed world-model step + the goal image."""
    fig, ax = plt.subplots(len(rows), len(steps) + 1, figsize=(cell[0] * (len(steps) + 1), cell[1] * len(rows)), squeeze=False)
    for i, (name, run, ep) in enumerate(rows):
        F = frames(res, run, ep)
        for j, s in enumerate(steps):
            ax[i, j].imshow(F[0 if s == 0 else s * 5 - 1, :, :224])
            if i == 0:
                ax[i, j].set_title(f"step {s}", fontsize=fs + 1)
        ax[i, -1].imshow(F[0, :, 224:])
        if i == 0:
            ax[i, -1].set_title("goal", fontsize=fs + 1)
        ax[i, 0].set_ylabel(name, fontsize=fs)
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout(pad=0.3)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--fig", default="figures")
    a = ap.parse_args()
    os.makedirs(a.fig, exist_ok=True)
    # the three planners on episode 12 of the seed-99 set
    strip(a.res, os.path.join(a.fig, "compare_ep12.png"),
          [("baseline $H{=}k{=}5$", "plan_H5_k5", 12), ("fixed $H{=}5$, $k{=}1$", "plan_H5_k1", 12), ("shrink, $k{=}1$", "shrink_k1", 12)],
          steps=[0, 5, 7, 10], cell=(1.8, 1.87), fs=9)
    # two episodes in which the shrinking horizon fails
    A = [("A: baseline", "seed101_plan_H5_k5", 2), ("A: shrink k=1", "seed101_shrink_k1", 2)]
    B = [("B: baseline", "seed103_plan_H5_k5", 0), ("B: shrink k=1", "seed103_shrink_k1", 0)]
    strip(a.res, os.path.join(a.fig, "fail_cases.png"), A + B, steps=[0, 1, 2, 3, 5, 7, 10])
    strip(a.res, os.path.join(a.fig, "fail_case_B.png"), [("baseline", *B[0][1:]), ("shrink k=1", *B[1][1:])], steps=[0, 1, 2, 3, 5, 7, 10])


if __name__ == "__main__":
    main()
