#!/usr/bin/env bash
# Waits until run_all.sh has finished (ALL_DONE in the VM log), then runs run_extra.sh blocking inside the kernel.
S=${COLAB_SESSION:-dinowm_l4}
cd "$(dirname "$0")/.."
until timeout 60 colab download -s "$S" /content/logs/all.log /tmp/all_q1.log >/dev/null 2>&1 && grep -q ALL_DONE /tmp/all_q1.log; do sleep 20; done
echo "$(date +%H:%M) first queue done, starting run_extra.sh"
colab exec -s "$S" --timeout 86400 -f tools/runner_extra.py
