"""Make tables and figures from results/*.json (run locally after downloading results).

  python exp/analyze.py --res results --fig figures

Two groups of runs are analysed separately:
  * grid:    one set of 20 episodes (seed 99), many (H, k) settings            -> exploratory
  * matched: baseline vs. shrinking horizon on several seeds x 20 episodes,    -> confirmatory, paired tests
             every seed run for all planners on the same GPU type
"""
import argparse
import glob
import json
import os

import numpy as np
import matplotlib
from scipy.stats import binomtest, mannwhitneyu, wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def wilson(p, n, z=1.96):
    if n == 0:
        return (0, 0)
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def label(r):
    if r["kind"] == "shrink":
        return f"shrink, k={r['k']}"
    if r["kind"] == "ablation" and r["config"].get("shrink"):
        return f"shrink, k={r['k']}, {r['config']['opt_steps']} it"
    if r["kind"] == "ablation":
        return f"H={r['H']}, k={r['k']}, {r['config']['opt_steps']} it"
    return f"H={r['H']}, k={r['k']}"


def wm_steps(r):
    """Imagined world-model steps per episode: sum of CEM horizons x iterations x samples (hardware independent)."""
    c = r["config"]
    hsum = sum(r["horizons"]) if "horizons" in r else r["n_plan_calls"] * c["H"]
    return hsum * c["opt_steps"] * c["num_samples"]


def prep(r, kind):
    r["H"], r["k"], r["kind"] = r["config"]["H"], r["config"]["k"], kind
    n = r["config"]["n_evals"]
    # block-only success at the final step (ignores the agent position)
    p, a = np.array(r["final_block_pos_err"]), np.array(r["final_block_ang_err"])
    r["block_success_final"] = float(((p < 20) & (a < np.pi / 9)).mean())
    r["wm_steps"] = wm_steps(r)
    r["time_per_ep"] = r["plan_time_total_s"] / n
    r["gpu_short"] = r["gpu"].split()[-1]
    return r


def load_runs(res_dir):
    """Grid runs on the seed-99 episodes (first run of every setting; *_v2 reruns belong to the matched group)."""
    runs = []
    for kind, pat in [("grid", "plan_H*_k*.json"), ("shrink", "shrink_k*.json"), ("ablation", "ablation_*.json")]:
        for f in sorted(glob.glob(os.path.join(res_dir, pat))):
            if f.endswith("_v2.json") or os.path.basename(f)[:-5] in MATCHED_SEED99:
                continue  # these runs belong to the matched comparison
            r = json.load(open(f))
            if "config" in r:  # skips queue placeholders
                runs.append(prep(r, kind))
    order = {"grid": 0, "shrink": 1, "ablation": 2}
    return sorted(runs, key=lambda r: (order[r["kind"]], r["H"], r["k"]))


def table(runs, out_dir):
    hdr = ("| config | GPU | plan calls | imagined WM steps / episode | success any step [95% CI] | success final [95% CI] | "
           "block-only final | median final block err (px) | plan time / episode (s) | peak VRAM (GB) |")
    lines = [hdr, "|" + "---|" * 10]
    tex = []
    prev = None
    for r in runs:
        n = r["config"]["n_evals"]
        lo, hi = wilson(r["success_rate_any"], n)
        flo, fhi = wilson(r["success_rate_final"], n)
        med = float(np.median(r["final_block_pos_err"]))
        lines.append(
            f"| {label(r)} | {r['gpu_short']} | {r['n_plan_calls']} | {r['wm_steps']} | {r['success_rate_any']:.2f} [{lo:.2f}, {hi:.2f}] | "
            f"{r['success_rate_final']:.2f} [{flo:.2f}, {fhi:.2f}] | {r['block_success_final']:.2f} | {med:.1f} | "
            f"{r['time_per_ep']:.1f} | {r['peak_vram_gb']:.1f} |")
        if prev is not None and prev != r["kind"]:
            tex.append("\\midrule")
        prev = r["kind"]
        name = label(r).replace("=", "{=}")
        t = f"{r['time_per_ep']:.0f}" + ("" if r["gpu_short"] == "T4" else "$^\\dagger$")
        tex.append(f"{name} & {r['wm_steps'] / 1000:.0f} & {r['success_rate_any']:.2f} & {r['success_rate_final']:.2f} "
                   f"{{\\scriptsize[{flo:.2f},{fhi:.2f}]}} & {r['block_success_final']:.2f} & {t} \\\\")
    tex = ["\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{lrrlrr}", "\\toprule",
           "config & steps & any & final [95\\% CI] & block & s/ep \\\\", "\\midrule"] + tex + \
          ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out_dir, "table_planning.md"), "w").write("\n".join(lines) + "\n")
    open(os.path.join(out_dir, "table_planning.tex"), "w").write("\n".join(tex) + "\n")
    print("\n".join(lines))


def fig_heatmap(runs, out_dir):
    grid = [r for r in runs if r["kind"] == "grid"]
    Hs = sorted({r["H"] for r in grid})
    ks = sorted({r["k"] for r in grid})
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.2))
    for ax, key, title in [(axs[0], "success_rate_any", "goal reached at any step"),
                           (axs[1], "success_rate_final", "at goal at the final step")]:
        M = np.full((len(Hs), len(ks)), np.nan)
        for r in grid:
            M[Hs.index(r["H"]), ks.index(r["k"])] = r[key]
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", origin="lower")
        for i in range(len(Hs)):
            for j in range(len(ks)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="w" if M[i, j] < 0.6 else "k")
        ax.set_xticks(range(len(ks)), ks)
        ax.set_yticks(range(len(Hs)), Hs)
        ax.set_xlabel("replan interval k")
        ax.set_ylabel("planning horizon H")
        ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=axs, label="success rate", shrink=0.9)
    fig.savefig(os.path.join(out_dir, "success_heatmap.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "success_heatmap.png"), dpi=200, bbox_inches="tight")


def fig_cost(runs, out_dir):
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    col = {"grid": "tab:blue", "shrink": "tab:red", "ablation": "tab:gray"}
    for r in runs:
        x, y = r["wm_steps"] / 1000, r["success_rate_final"]
        ax.plot(x, y, "o", color=col[r["kind"]])
        ax.annotate(label(r).replace(", ", ","), (x, y), textcoords="offset points", xytext=(3, 3), fontsize=6.5)
    ax.set_xscale("log")
    ax.set_xlabel("imagined world-model steps per episode (thousands)")
    ax.set_ylabel("success at final step (20 episodes)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "success_vs_time.pdf"))
    fig.savefig(os.path.join(out_dir, "success_vs_time.png"), dpi=200)


# ----------------------------------------------------------------------------------------------------------------
# Matched comparison: same episodes (seed), same GPU type, per-step success logged for every episode.
# ----------------------------------------------------------------------------------------------------------------
SEEDS = [99, 100, 101, 102, 103]
PLANNERS = [  # key, text label, tex label, file for seed 99, file pattern for the other seeds
    ("base", "baseline, 10 it", "baseline, 10 it", "plan_H5_k5_v2", "seed{}_plan_H5_k5"),
    ("base_20it", "baseline, 20 it", "baseline, 20 it", "ablation_H5_k5_opt20", "seed{}_ablation_H5_k5_opt20"),
    ("shrink_k1", "shrink k=1, 10 it", "shrink $k{=}1$, 10 it", "shrink_k1_v2", "seed{}_shrink_k1"),
    ("shrink_k1_5it", "shrink k=1, 5 it", "shrink $k{=}1$, 5 it", "ablation_shrink_k1_opt5", "seed{}_ablation_shrink_k1_opt5"),
    ("shrink_k1_2it", "shrink k=1, 2 it", "shrink $k{=}1$, 2 it", "ablation_shrink_k1_opt2", "seed{}_ablation_shrink_k1_opt2"),
    ("shrink_k2", "shrink k=2, 10 it", "shrink $k{=}2$, 10 it", "shrink_k2_v2", "seed{}_shrink_k2"),
]
MATCHED_SEED99 = {p[3] for p in PLANNERS}
# table blocks: (reference baseline, planners compared with it); the first two blocks are equal-compute pairs
BLOCKS = [("base", ["shrink_k1_5it"]), ("base_20it", ["shrink_k1"]), ("base", ["shrink_k1_2it", "shrink_k2"])]


def load_matched(res_dir):
    """{planner: {seed: run}} for runs that logged per-step success."""
    out = {}
    for key, _, _, f99, pat in PLANNERS:
        out[key] = {}
        for sd in SEEDS:
            f = os.path.join(res_dir, (f99 if sd == 99 else pat.format(sd)) + ".json")
            if os.path.exists(f):
                r = json.load(open(f))
                if "config" in r and "success_steps" in r:
                    out[key][sd] = prep(r, "matched")
    return out


def stack(runs_by_seed, seeds):
    return np.concatenate([np.array(runs_by_seed[sd]["success_steps"]) for sd in seeds], axis=1).astype(bool)


def metrics(S, g):
    """Per-episode outcomes from the (steps, n) success matrix; g = index of the goal step."""
    return {"any": S.any(0).astype(float), "final": S[-1].astype(float), "hold": S[g:].mean(0)}


def paired(mb, mr, clusters=None):
    """Two-sided paired tests of planner vs. baseline on the same episodes.
    any/final: exact sign test on discordant pairs (McNemar); hold: Wilcoxon signed-rank.
    With clusters (trajectory id per episode) the tests are repeated on one mean difference per trajectory."""
    out = {}
    for name in ["any", "final", "hold"]:
        d = mr[name] - mb[name]
        w, l = int((d > 0).sum()), int((d < 0).sum())
        if name == "hold":
            p = float(wilcoxon(d).pvalue) if w + l else 1.0
        else:
            p = float(binomtest(w, w + l, 0.5).pvalue) if w + l else 1.0
        out[name] = {"base": float(mb[name].mean()), "val": float(mr[name].mean()), "wins": w, "losses": l, "p": p}
        if clusters is not None:
            dc = np.array([d[clusters == c].mean() for c in np.unique(clusters)])
            out[name].update({"n_clusters": int(len(dc)), "cluster_wins": int((dc > 0).sum()),
                              "cluster_losses": int((dc < 0).sum()),
                              "p_cluster": float(wilcoxon(dc).pvalue) if np.any(dc != 0) else 1.0})
    return out


def fmt_p(p):
    return "<.001" if p < 0.001 else f"{p:.3f}".lstrip("0") if p < 0.1 else f"{p:.2f}".lstrip("0")


def per_ep_model_err(r):
    return np.stack([np.array(c).mean(axis=1) for c in r["chunk_latent_err"]]).mean(axis=0)


def matched_analysis(res_dir, out_dir):
    M = load_matched(res_dir)
    present = [p for p in PLANNERS if M[p[0]]]
    if not M["base"] or len(present) < 2:
        return None
    complete = [p for p in present if all(sd in M[p[0]] for sd in SEEDS)]
    common = SEEDS if len(complete) >= 2 and complete[0][0] == "base" else []
    tid_file = os.path.join(res_dir, "target_ids.json")
    tids = json.load(open(tid_file)) if os.path.exists(tid_file) else None
    if tids:
        bad = [sd for sd in SEEDS if str(sd) in tids and tids[str(sd)]["matches_cached_targets"] is False]
        assert not bad, f"target replay does not match the cached targets for seeds {bad}"

    def clusters_for(seeds):
        if not tids or any(str(sd) not in tids for sd in seeds):
            return None
        return np.concatenate([np.array(tids[str(sd)]["traj_id"]) for sd in seeds])

    stats = {"common_seeds": common, "planners": {}, "pairwise": {}, "n_valid_trajectories": tids and tids.get("n_valid_trajectories")}
    g = next(iter(M["base"].values()))["config"]["goal_H"] - 1

    # pairwise: every planner against the baseline on all seeds they share (printed, for intermediate looks)
    print("\nmatched comparison, pairwise (planner vs. baseline on the seeds both have):")
    for key, lab, _, _, _ in present[1:]:
        seeds = [sd for sd in SEEDS if sd in M[key] and sd in M["base"]]
        gpus = {M[k][sd]["gpu_short"] for k in ("base", key) for sd in seeds}
        mb, mr = metrics(stack(M["base"], seeds), g), metrics(stack(M[key], seeds), g)
        st = paired(mb, mr, clusters_for(seeds))
        stats["pairwise"][key] = {"seeds": seeds, "n": int(len(mb["any"])), "gpus": sorted(gpus), **st}
        print(f"  {lab:18s} vs baseline, 10 it: seeds {seeds} n={len(mb['any'])} gpu={sorted(gpus)}")
        for name in ["any", "final", "hold"]:
            x = st[name]
            extra = (f" | per trajectory ({x['n_clusters']}): +{x['cluster_wins']}/-{x['cluster_losses']} p={x['p_cluster']:.2g}"
                     if "p_cluster" in x else "")
            print(f"    {name:5s} base {x['base']:.2f} -> {x['val']:.2f}  (+{x['wins']}/-{x['losses']}, p={x['p']:.2g}){extra}")

    # strict table: all planners on the same seeds, grouped by compute budget (imagined world-model steps).
    # p-values compare a planner with the baseline of the same block (last block: with the 10-iteration baseline).
    if not common:
        open(os.path.join(out_dir, "table_matched.tex"), "w").write("\\res{[matched table: not all planners have a common seed yet]}\n")
    if common:
        n = stack(M["base"], common).shape[1]
        cl = clusters_for(common)
        have = {p[0]: p for p in complete}
        met = {k: metrics(stack(M[k], common), g) for k in have}
        md = [f"Seeds {common}, n = {n} episodes per planner, GPU {sorted({M['base'][sd]['gpu_short'] for sd in common})}", "",
              "| planner | imagined WM steps | any [95% CI] (p) | final [95% CI] (p) | at goal, steps 5-10 (p) | s/ep | p compared with |",
              "|---|---|---|---|---|---|---|"]
        tex = ["\\setlength{\\tabcolsep}{2.5pt}", "\\begin{tabular}{lrcccr}", "\\toprule",
               "planner & steps & any & final & at goal & s/ep \\\\"]
        shown = set()
        for ref, others in BLOCKS:
            rows = [k for k in ([ref] if ref not in shown else []) + others if k in have]
            if not rows or ref not in have:
                continue
            tex.append("\\midrule")
            for key in rows:
                _, lab, tlab, _, _ = have[key]
                m = met[key]
                t = float(np.mean([M[key][sd]["time_per_ep"] for sd in common]))
                ws = M[key][common[0]]["wm_steps"]
                st = paired(met[ref], m, cl) if key != ref else None
                stats["planners"][key] = {"n": n, "any": float(m["any"].mean()), "final": float(m["final"].mean()),
                                          "hold": float(m["hold"].mean()), "time_per_ep": t, "wm_steps": ws,
                                          "ref": ref if st else None, "tests": st,
                                          "all_hold": int(stack(M[key], common)[g:].all(0).sum()),
                                          "peak_vram_gb": float(max(M[key][sd]["peak_vram_gb"] for sd in common)),
                                          "any_ci": wilson(m["any"].mean(), n), "final_ci": wilson(m["final"].mean(), n)}
                cells_md, cells_tex = [], []
                for name in ["any", "final", "hold"]:
                    v = m[name].mean()
                    ci = "" if name == "hold" else " [%.2f, %.2f]" % wilson(v, n)
                    if st:
                        cells_md.append(f"{v:.2f}{ci} ({fmt_p(st[name]['p'])})")
                        cells_tex.append(f"{v:.2f} {{\\scriptsize({fmt_p(st[name]['p'])})}}")
                    else:
                        cells_md.append(f"{v:.2f}{ci}")
                        cells_tex.append(f"{v:.2f}")
                md.append(f"| {lab} | {ws} | " + " | ".join(cells_md) + f" | {t:.1f} | {have[ref][1] if st else '-'} |")
                tex.append(f"{tlab} & {ws / 1000:.0f} & " + " & ".join(cells_tex) + f" & {t:.0f} \\\\")
                shown.add(key)
        # effect of compute within a planner (same episodes): more iterations vs. fewer
        stats["compute_effect"] = {}
        for lo, hi in [("base", "base_20it"), ("shrink_k1_5it", "shrink_k1"), ("shrink_k1_2it", "shrink_k1_5it")]:
            if lo in have and hi in have:
                stats["compute_effect"][f"{lo}->{hi}"] = paired(met[lo], met[hi], cl)
        tex += ["\\bottomrule", "\\end{tabular}"]
        open(os.path.join(out_dir, "table_matched.md"), "w").write("\n".join(md) + "\n")
        open(os.path.join(out_dir, "table_matched.tex"), "w").write("\n".join(tex) + "\n")
        print("\n" + "\n".join(md))

        # confirmation on the seeds collected after the at-goal metric had been fixed (it was chosen on seed 99),
        # for the equal-compute pair
        later = [sd for sd in common if sd != 99]
        if later and "shrink_k1_5it" in have:
            st = paired(metrics(stack(M["base"], later), g), metrics(stack(M["shrink_k1_5it"], later), g), clusters_for(later))
            stats["eq_without_seed99"] = {"seeds": later, "n": 20 * len(later), **st}
            print(f"\nshrink k=1, 5 it vs baseline, 10 it without seed 99 (n={20 * len(later)}): " +
                  ", ".join(f"{k} {v['base']:.2f}->{v['val']:.2f} p={v['p']:.2g}" for k, v in st.items()))

    # model error of the executed chunks vs. outcome, pooled over all matched seeds of a planner
    print("\nin-the-loop latent error vs. outcome (pooled, split by success at the final step):")
    stats["model_error"] = {}
    for key, lab, _, _, _ in present:
        seeds = sorted(M[key])
        e = np.concatenate([per_ep_model_err(M[key][sd]) for sd in seeds])
        ok = stack(M[key], seeds)[-1]
        if ok.all() or not ok.any():
            continue
        p = float(mannwhitneyu(e[~ok], e[ok]).pvalue)
        stats["model_error"][key] = {"n_success": int(ok.sum()), "n_fail": int((~ok).sum()), "mean_success": float(e[ok].mean()),
                                     "mean_fail": float(e[~ok].mean()), "median_success": float(np.median(e[ok])),
                                     "median_fail": float(np.median(e[~ok])), "p_mannwhitney": p}
        print(f"  {lab:18s} success n={ok.sum():3d} mean {e[ok].mean():.3f} | failure n={(~ok).sum():3d} mean {e[~ok].mean():.3f} | Mann-Whitney p={p:.3f}")

    # rerun noise: same configuration and episodes on a T4 and on an L4
    print("\nrerun noise (same config + episodes, different GPU): episodes whose any-step outcome differs")
    stats["rerun"] = {}
    for a, b in [("plan_H5_k5", "plan_H5_k5_v2"), ("shrink_k1", "shrink_k1_v2"), ("shrink_k2", "shrink_k2_v2")]:
        fa, fb = [os.path.join(res_dir, x + ".json") for x in (a, b)]
        if os.path.exists(fa) and os.path.exists(fb):
            ra, rb = json.load(open(fa)), json.load(open(fb))
            x, y = np.array(ra["per_episode_success_any"]), np.array(rb["per_episode_success_any"])
            stats["rerun"][a] = {"gpus": [ra["gpu"], rb["gpu"]], "n_diff": int((x != y).sum()), "n": int(len(x)),
                                 "final": [ra["success_rate_final"], rb["success_rate_final"]]}
            print(f"  {a}: {int((x != y).sum())}/{len(x)}  final {ra['success_rate_final']:.2f} ({ra['gpu']}) vs {rb['success_rate_final']:.2f} ({rb['gpu']})")
    json.dump(stats, open(os.path.join(out_dir, "stats_matched.json"), "w"), indent=1)
    return M, common


def fig_success_curve(res_dir, M, common, out_dir):
    """Fraction of episodes at the goal after every executed step, pooled over the matched seeds (Wilson 95% band)."""
    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    x = np.arange(1, 11)
    # same line style = same compute: solid 10k imagined steps per episode, dashed 20k
    curves = [("base", "baseline", dict(color="k", lw=2.2)),
              ("shrink_k1_5it", "shrinking horizon, same compute", dict(color="tab:red", lw=2.2)),
              ("base_20it", "baseline, 2x compute", dict(color="k", lw=1.2, ls="--")),
              ("shrink_k1", "shrinking horizon, 2x compute", dict(color="tab:red", lw=1.2, ls="--"))]
    for key, lab, st in curves:
        if not M[key] or not all(sd in M[key] for sd in common):
            continue
        S = stack(M[key], common)
        m, n = S.mean(1), S.shape[1]
        ax.plot(x, m, marker=".", label=lab, **st)
        if key in ("base", "shrink_k1_5it"):
            lo, hi = zip(*[wilson(v, n) for v in m])
            ax.fill_between(x, lo, hi, color=st["color"], alpha=0.12, lw=0)
    # shrink removed: fixed H=5, k=1 with 10 CEM iterations per replan = 5x the baseline's imagined steps
    # (mean curves; seed 99 and, if available, seed 100)
    cur = [json.load(open(f)) for f in [os.path.join(res_dir, "plan_H5_k1.json"), os.path.join(res_dir, "seed100_plan_H5_k1.json")]
           if os.path.exists(f)]
    if cur:
        n = sum(len(r["per_episode_success_any"]) for r in cur)
        m = sum(np.array(r["success_curve"]) * len(r["per_episode_success_any"]) for r in cur) / n
        ax.plot(x, m, marker=".", color="tab:green", lw=1.3, label=f"fixed horizon, replan every step ({n} episodes)")
    ax.axvline(5, ls=":", c="gray", lw=1)
    ax.set_xlabel("executed world-model steps (goal sampled 5 steps ahead)")
    ax.set_ylabel("fraction of episodes at goal")
    ax.set_ylim(-0.02, 1.02)
    # legend below the axes, read row by row: baseline | shrinking horizon at the same compute
    h, l = ax.get_legend_handles_labels()
    order = [i for i in (0, 2, 4, 1, 3) if i < len(h)]
    ax.legend([h[i] for i in order], [l[i] for i in order], fontsize=7, ncol=2, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.17), columnspacing=1.5, handlelength=2.4)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "success_over_steps.pdf"))
    fig.savefig(os.path.join(out_dir, "success_over_steps.png"), dpi=200)


# ----------------------------------------------------------------------------------------------------------------
# numbers.tex: every result quoted in the report text is a LaTeX macro generated here from the raw JSONs,
# so the text cannot drift from the data. Missing runs give a red "?".
# ----------------------------------------------------------------------------------------------------------------
WORD = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "8": "eight"}
GRID_FILES = {  # macro stem -> result file
    "HoneKone": "plan_H1_k1", "HtwoKone": "plan_H2_k1", "HtwoKtwo": "plan_H2_k2", "HthreeKone": "plan_H3_k1",
    "HthreeKthree": "plan_H3_k3", "HfiveKone": "plan_H5_k1", "HfiveKtwo": "plan_H5_k2", "HfiveKfive": "plan_H5_k5",
    "HeightKfour": "plan_H8_k4", "HeightKeight": "plan_H8_k8", "ShrinkKone": "shrink_k1", "ShrinkKtwo": "shrink_k2",
    "ShrinkKfive": "shrink_k5", "AblHfiveKone": "ablation_H5_k1_opt2", "AblHthreeKone": "ablation_H3_k1_opt4",
    "SeedHfiveKone": "seed100_plan_H5_k1", "PaperBase": "paper_plan_H5_k5", "PaperKone": "paper_shrink_k1",
    "AblShrinkFive": "ablation_shrink_k1_opt5", "AblShrinkTwo": "ablation_shrink_k1_opt2", "AblBaseMore": "ablation_H5_k5_opt20",
}
MISSING = "\\res{?}"


def p_tex(p):
    return "p{<}0.001" if p < 0.001 else f"p{{=}}{p:.3f}" if p < 0.1 else f"p{{=}}{p:.2f}"


def write_numbers(res_dir, out_dir):
    N = {}

    def put(name, val):
        assert name.isalpha(), name
        N[name] = val

    def load(f):
        f = os.path.join(res_dir, f + ".json")
        r = json.load(open(f)) if os.path.exists(f) else None
        return r if r and "config" in r else None

    # --- single runs (20 episodes each)
    for stem, f in GRID_FILES.items():
        r = load(f)
        if r is None:
            for k in ["Any", "Final", "Block", "Time", "Hold", "AnyCI", "FinalCI", "Vram", "AgentMed", "BlockMed"]:
                put("g" + stem + k, MISSING)
            continue
        r = prep(r, "grid")
        n = r["config"]["n_evals"]
        put("g" + stem + "Any", f"{r['success_rate_any']:.2f}")
        put("g" + stem + "Final", f"{r['success_rate_final']:.2f}")
        put("g" + stem + "AnyCI", "[%.2f, %.2f]" % wilson(r["success_rate_any"], n))
        put("g" + stem + "FinalCI", "[%.2f, %.2f]" % wilson(r["success_rate_final"], n))
        put("g" + stem + "Block", f"{r['block_success_final']:.2f}")
        put("g" + stem + "Time", f"{r['time_per_ep']:.0f}")
        put("g" + stem + "Vram", f"{r['peak_vram_gb']:.1f}")
        # median final position error of the block and (runs that logged it) of the agent, in px
        put("g" + stem + "BlockMed", f"{np.median(r['final_block_pos_err']):.0f}")
        put("g" + stem + "AgentMed", f"{np.median(np.array(r['agent_pos_err_steps'])[-1]):.0f}" if "agent_pos_err_steps" in r else MISSING)
        put("g" + stem + "Hold", f"{np.array(r['success_curve'])[r['config']['goal_H'] - 1:].mean():.2f}")
    # fixed H=5, k=1 pooled over the two episode sets it was run on
    rs = [r for r in (load("plan_H5_k1"), load("seed100_plan_H5_k1")) if r]
    put("gHfiveKonePooledN", str(sum(r["config"]["n_evals"] for r in rs)))
    put("gHfiveKonePooledFinal", f"{np.mean([r['success_rate_final'] for r in rs]):.2f}")
    put("gHfiveKonePooledAny", f"{np.mean([r['success_rate_any'] for r in rs]):.2f}")
    # paper CEM settings, paired on the seed-99 episodes
    pb, pk = load("paper_plan_H5_k5"), load("paper_shrink_k1")
    if pb and pk and "success_steps" in pb:
        g = pb["config"]["goal_H"] - 1
        st = paired(metrics(np.array(pb["success_steps"], bool), g), metrics(np.array(pk["success_steps"], bool), g))
        put("gPaperPhold", p_tex(st["hold"]["p"]))
    else:
        put("gPaperPhold", MISSING)

    # --- matched comparison (p-values: against the baseline with the same compute, see BLOCKS)
    sf = os.path.join(out_dir, "stats_matched.json")
    S = json.load(open(sf)) if os.path.exists(sf) else {}
    P = S.get("planners", {})
    put("mN", str(P["base"]["n"]) if P else MISSING)
    put("mNseeds", str(len(S.get("common_seeds", []))) if P else MISSING)
    put("mNtraj", str(S["n_valid_trajectories"]) if S.get("n_valid_trajectories") else MISSING)
    put("mNcl", MISSING)
    tested = {"shrink_k1": "Kone", "shrink_k1_2it": "Abl", "shrink_k2": "Ktwo", "shrink_k1_5it": "Eq"}
    for key, stem in [("base", "Base"), ("base_20it", "BaseMore")] + list(tested.items()):
        x = P.get(key)
        fields = ["Any", "Final", "Hold", "Time", "AnyCI", "FinalCI", "Vram", "AllHold"]
        if key in tested:
            fields += [a + b for a in ["Pany", "Pfinal", "Phold"] for b in ["", "Cl"]] + \
                      [a + b for a in ["Any", "Final", "Hold"] for b in ["W", "L", "ClW", "ClL"]]
        if not x:
            for k in fields:
                put("m" + stem + k, MISSING)
            continue
        put("m" + stem + "Any", f"{x['any']:.2f}")
        put("m" + stem + "Final", f"{x['final']:.2f}")
        put("m" + stem + "Hold", f"{x['hold']:.2f}")
        put("m" + stem + "Time", f"{x['time_per_ep']:.0f}")
        put("m" + stem + "Vram", f"{x['peak_vram_gb']:.1f}")
        put("m" + stem + "AllHold", str(x["all_hold"]))
        put("m" + stem + "AnyCI", "[%.2f, %.2f]" % tuple(x["any_ci"]))
        put("m" + stem + "FinalCI", "[%.2f, %.2f]" % tuple(x["final_ci"]))
        if key in tested:
            for name, cap in [("any", "Any"), ("final", "Final"), ("hold", "Hold")]:
                t = x["tests"][name]
                put("m" + stem + "P" + name, p_tex(t["p"]))
                put("m" + stem + cap + "W", str(t["wins"]))
                put("m" + stem + cap + "L", str(t["losses"]))
                for k, v in [("P" + name + "Cl", p_tex(t["p_cluster"]) if "p_cluster" in t else MISSING),
                             (cap + "ClW", str(t["cluster_wins"]) if "p_cluster" in t else MISSING),
                             (cap + "ClL", str(t["cluster_losses"]) if "p_cluster" in t else MISSING)]:
                    put("m" + stem + k, v)
                if "n_clusters" in t:
                    put("mNcl", str(t["n_clusters"]))
    # effect of more CEM iterations within a planner
    for pair, stem in [("base->base_20it", "cBase"), ("shrink_k1_5it->shrink_k1", "cShrink"), ("shrink_k1_2it->shrink_k1_5it", "cShrinkLow")]:
        t = S.get("compute_effect", {}).get(pair)
        for name in ["any", "final", "hold"]:
            put(stem + "P" + name, p_tex(t[name]["p"]) if t else MISSING)
    # pooled success curve: baseline at the goal step, its minimum in between, at the end; shrink range from step 5
    M = load_matched(res_dir)
    common = S.get("common_seeds", [])
    cur = {}
    if P and common:
        cb = stack(M["base"], common).mean(1)
        cur = {"mBaseStepFive": cb[4], "mBaseMidMin": cb[5:9].min(), "mBaseStepTen": cb[9]}
        for key, stem in [("shrink_k1", "Kone"), ("shrink_k1_5it", "Eq")]:
            if key in P:
                c = stack(M[key], common).mean(1)
                cur.update({f"m{stem}LateMin": c[4:].min(), f"m{stem}LateMax": c[4:].max()})
    for k in ["mBaseStepFive", "mBaseMidMin", "mBaseStepTen", "mKoneLateMin", "mKoneLateMax", "mEqLateMin", "mEqLateMax"]:
        put(k, f"{cur[k]:.2f}" if k in cur else MISSING)
    # --- failure analysis of the shrinking horizon (k=1) against the baseline on the matched episodes
    FKEYS = ["fKoneN", "fBaseN", "fBoth", "fKoneBlock", "fKoneAngle", "fKoneAgent", "fKoneBlockMed", "fKoneNever",
             "fKoneMissFive", "fKoneRecover", "fBaseMissFive", "fBaseRecover", "fKoneAllHold", "fBaseAllHold",
             "fKoneTraj", "fTopN", "fTopEps", "fTopBaseFinal", "fTopKoneFinal", "fTopErr", "fRestErr", "fRestN",
             "fRestBaseFinal", "fRestKoneFinal"]
    tid_file = os.path.join(res_dir, "target_ids.json")
    if P and common and os.path.exists(tid_file):
        Sb, Sk = stack(M["base"], common), stack(M["shrink_k1"], common)
        cat = lambda key: np.concatenate([np.array(M["shrink_k1"][sd][key])[-1] for sd in common])
        bp, ba, ag = cat("block_pos_err_steps"), cat("block_ang_err_steps"), cat("agent_pos_err_steps")
        err = np.concatenate([per_ep_model_err(M["shrink_k1"][sd]) for sd in common])
        tj = json.load(open(tid_file))
        ids = np.concatenate([np.array(tj[str(sd)]["traj_id"]) for sd in common])
        fb, fk = ~Sb[-1], ~Sk[-1]
        put("fKoneN", str(int(fk.sum()))); put("fBaseN", str(int(fb.sum()))); put("fBoth", str(int((fb & fk).sum())))
        put("fKoneBlock", str(int((fk & (bp >= 20)).sum())))
        put("fKoneAngle", str(int((fk & (ba >= np.pi / 9)).sum())))
        put("fKoneAgent", str(int((fk & (bp < 20) & (ba < np.pi / 9)).sum())))
        put("fKoneBlockMed", f"{np.median(bp[fk]):.0f}")
        put("fKoneNever", str(int((~Sk.any(0)).sum())))
        g = M["base"][common[0]]["config"]["goal_H"] - 1
        put("fKoneMissFive", str(int((~Sk[g]).sum()))); put("fKoneRecover", str(int((~Sk[g] & Sk[-1]).sum())))
        put("fBaseMissFive", str(int((~Sb[g]).sum()))); put("fBaseRecover", str(int((~Sb[g] & Sb[-1]).sum())))
        put("fKoneAllHold", str(int(Sk[g:].all(0).sum()))); put("fBaseAllHold", str(int(Sb[g:].all(0).sum())))
        u, c = np.unique(ids[fk], return_counts=True)
        top = u[c.argmax()]
        m = ids == top
        put("fKoneTraj", str(len(u))); put("fTopN", str(int(c.max()))); put("fTopEps", str(int(m.sum())))
        put("fTopBaseFinal", f"{Sb[-1][m].mean():.2f}"); put("fTopKoneFinal", f"{Sk[-1][m].mean():.2f}")
        put("fTopErr", f"{err[m].mean():.3f}"); put("fRestErr", f"{err[~m].mean():.3f}"); put("fRestN", str(int((~m).sum())))
        if err[m].mean() < max(err[ids == t].mean() for t in np.unique(ids)):
            print("WARNING: the trajectory with most failures does NOT have the highest model error -- fix the text")
        put("fRestBaseFinal", f"{Sb[-1][~m].mean():.2f}"); put("fRestKoneFinal", f"{Sk[-1][~m].mean():.2f}")
    else:
        for k in FKEYS:
            put(k, MISSING)
    # seeds collected after the at-goal metric was fixed
    L = S.get("eq_without_seed99")
    put("mLateN", str(L["n"]) if L else MISSING)
    for name, cap in [("any", "Any"), ("final", "Final"), ("hold", "Hold")]:
        put("mLateBase" + cap, f"{L[name]['base']:.2f}" if L else MISSING)
        put("mLateEq" + cap, f"{L[name]['val']:.2f}" if L else MISSING)
        put("mLateP" + name, p_tex(L[name]["p"]) if L else MISSING)
    # in-the-loop model error vs. outcome
    for key, stem in [("base", "Base"), ("shrink_k1", "Kone")]:
        e = S.get("model_error", {}).get(key)
        put("e" + stem + "Succ", f"{e['mean_success']:.3f}" if e else MISSING)
        put("e" + stem + "Fail", f"{e['mean_fail']:.3f}" if e else MISSING)
        put("e" + stem + "Nfail", str(e["n_fail"]) if e else MISSING)
        put("e" + stem + "Nsucc", str(e["n_success"]) if e else MISSING)
        put("e" + stem + "P", p_tex(e["p_mannwhitney"]) if e else MISSING)
    # rerun noise
    for a, stem in [("plan_H5_k5", "Base"), ("shrink_k1", "Kone")]:
        x = S.get("rerun", {}).get(a)
        put("rerun" + stem, str(x["n_diff"]) if x else MISSING)
    lines = ["% generated by exp/analyze.py -- do not edit"] + [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(N.items())]
    open(os.path.join(out_dir, "numbers.tex"), "w").write("\n".join(lines) + "\n")
    missing = sorted(k for k, v in N.items() if v == MISSING)
    print(f"\nnumbers.tex: {len(N)} macros, {len(missing)} still missing" + (": " + " ".join(missing) if missing else ""))


def fig_pred_error(res_dir, out_dir):
    f = os.path.join(res_dir, "pred_error.json")
    if not os.path.exists(f):
        return None
    r = json.load(open(f))
    h = np.array(r["h"])
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
    for key, lab in [("latent_mse", "DINO-WM"), ("latent_mse_copy_baseline", "copy first frame")]:
        m, s = np.array(r[key]["mean"]), np.array(r[key]["sem"])
        axs[0].plot(h, m, marker="o", label=lab)
        axs[0].fill_between(h, m - s, m + s, alpha=0.2)
    axs[0].set_ylabel("latent MSE")
    for key, lab in [("block_pos_err_px_pred", "probe(pred) vs true"),
                     ("block_pos_err_px_probe_floor", "probe(real) vs true (floor)"),
                     ("block_pos_disagreement_px", "probe(pred) vs probe(real)")]:
        if key not in r:
            continue
        m, s = np.array(r[key]["mean"]), np.array(r[key]["sem"])
        axs[1].plot(h, m, marker="o", label=lab)
        axs[1].fill_between(h, m - s, m + s, alpha=0.2)
    axs[1].axhline(20, ls="--", c="gray", lw=1)
    axs[1].set_ylabel("T-block position error (px)")
    for key, lab in [("block_ang_err_rad_pred", "predicted"), ("block_ang_err_rad_probe_floor", "floor")]:
        m = np.degrees(np.array(r[key]["mean"]))
        axs[2].plot(h, m, marker="o", label=lab)
    axs[2].axhline(20, ls="--", c="gray", lw=1)
    axs[2].set_ylabel("T-block angle error (deg)")
    for ax in axs:
        ax.set_xlabel("open-loop prediction step h (x5 env steps)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "pred_error.pdf"))
    fig.savefig(os.path.join(out_dir, "pred_error.png"), dpi=200)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--fig", default="figures")
    a = ap.parse_args()
    os.makedirs(a.fig, exist_ok=True)
    runs = load_runs(a.res)
    if runs:
        table(runs, a.fig)
        fig_heatmap(runs, a.fig)
        fig_cost(runs, a.fig)
    m = matched_analysis(a.res, a.fig)
    if m and m[1]:
        fig_success_curve(a.res, m[0], m[1], a.fig)
    write_numbers(a.res, a.fig)
    pe = fig_pred_error(a.res, a.fig)
    if pe:
        print("pred error h:", pe["h"])
        print("latent  :", np.round(pe["latent_mse"]["mean"], 4))
        print("pos px  :", np.round(pe["block_pos_err_px_pred"]["mean"], 1))


if __name__ == "__main__":
    main()
