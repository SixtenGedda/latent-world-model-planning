#!/usr/bin/env bash
# Prioritised experiment queue (most important first). Finished JSONs are skipped, so it can be resumed.
# Also packs results+logs into /content/results.tgz after every run (fetched with `colab download`).
cd /content/exp
mkdir -p /content/results /content/logs
F="Warn|version_base|Hydra|Gym|gym|^$"
pack() { (cd /content && tar czf results.tgz.tmp results logs && mv results.tgz.tmp results.tgz); }
run() {  # name args...
  out=/content/results/$1.json; shift
  [ -f "$out" ] && return
  echo "=== $out $(date)"
  python -u run_planning.py "$@" --out "$out" 2>&1 | grep --line-buffered -Ev "$F"
  pack
}
run shrink_k1 --shrink --k 1
run plan_H1_k1 --H 1 --k 1
run plan_H2_k2 --H 2 --k 2
run plan_H8_k8 --H 8 --k 8
run shrink_k2 --shrink --k 2
[ -f /content/results/pred_error.json ] || python -u pred_error.py --out /content/results/pred_error.json 2>&1 | grep --line-buffered -Ev "$F"
pack
run plan_H3_k1 --H 3 --k 1
run plan_H2_k1 --H 2 --k 1
run plan_H5_k5_v2 --H 5 --k 5
run shrink_k1_v2 --shrink --k 1
run ablation_shrink_k1_opt2 --shrink --k 1 --opt_steps 2
# more episodes: 4 extra seeds x 20 episodes (same start/goal pairs for every planner within a seed)
for sd in 100 101 102 103; do
  run seed${sd}_plan_H5_k5 --H 5 --k 5 --seed $sd --n_videos 4
  run seed${sd}_shrink_k1 --shrink --k 1 --seed $sd --n_videos 4
  run seed${sd}_shrink_k2 --shrink --k 2 --seed $sd --n_videos 4
done
# which validation trajectory each episode comes from (for trajectory-clustered statistics)
[ -f /content/results/target_ids.json ] || python -u dump_targets.py 2>&1 | grep --line-buffered -Ev "$F"
pack
# compute-matched shrinking horizon (20 CEM iterations per episode, same as the baseline) on the extra seeds
for sd in 100 101 102 103; do
  run seed${sd}_ablation_shrink_k1_opt2 --shrink --k 1 --opt_steps 2 --seed $sd --n_videos 0
done
run shrink_k2_v2 --shrink --k 2
run shrink_k5 --shrink --k 5
run plan_H5_k2 --H 5 --k 2
run plan_H8_k4 --H 8 --k 4
run ablation_H5_k1_opt2 --H 5 --k 1 --opt_steps 2
run ablation_H3_k1_opt4 --H 3 --k 1 --opt_steps 4
# shrink removed (fixed H=5, k=1) on a second set of episodes
run seed100_plan_H5_k1 --H 5 --k 1 --seed 100 --n_videos 4
# paper CEM settings (300 samples / top-30 / 30 iterations)
run paper_plan_H5_k5 --H 5 --k 5 --num_samples 300 --topk 30 --opt_steps 30
run paper_shrink_k1 --shrink --k 1 --num_samples 300 --topk 30 --opt_steps 30
pack
echo ALL_DONE
