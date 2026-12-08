#!/usr/bin/env bash
# Second queue (started after run_all.sh): equal-compute comparison first, then the remaining grid points.
# Finished JSONs are skipped, so it can be resumed.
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
# placeholders were used to make run_all.sh skip the runs that are queued here in a different order
grep -l '"placeholder"' /content/results/*.json 2>/dev/null | xargs -r rm -f

# equal compute, measured in imagined world-model steps per episode (samples x iterations x horizon):
#   baseline (5,5), 10 it : 10k      shrink k=1, 10 it : 20k      (both already run)
#   shrink k=1,  5 it     : 10k  = baseline's budget
#   baseline (5,5), 20 it : 20k  = shrink's budget
run ablation_shrink_k1_opt5 --shrink --k 1 --opt_steps 5 --n_videos 0
for sd in 100 101 102 103; do
  run seed${sd}_ablation_shrink_k1_opt5 --shrink --k 1 --opt_steps 5 --seed $sd --n_videos 0
done
run ablation_H5_k5_opt20 --H 5 --k 5 --opt_steps 20 --n_videos 0
for sd in 100 101 102 103; do
  run seed${sd}_ablation_H5_k5_opt20 --H 5 --k 5 --opt_steps 20 --seed $sd --n_videos 0
done
# remaining grid points on the seed-99 episodes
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
echo QUEUE2_DONE
