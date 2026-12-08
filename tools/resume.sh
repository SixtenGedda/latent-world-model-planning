#!/usr/bin/env bash
# Recreate the Colab VM after it was reclaimed: restore code + finished results, run the setup, record the software
# environment, then run the queue (finished runs are skipped) blocking inside the kernel. Run tools/watch.sh alongside.
S=${COLAB_SESSION:-dinowm_l4}
cd "$(dirname "$0")/.."
colab new -s "$S" --gpu "${GPU:-L4}" 2>&1 | tail -1
tools/sync.sh "$S"
colab exec -s "$S" <<<'import os; os.makedirs("/content/results", exist_ok=True)' >/dev/null 2>&1
for f in results/*.json results/targets_seed*_n20_gH5.pkl; do
  grep -q '"placeholder"' "$f" 2>/dev/null && continue
  colab upload -s "$S" "$f" "/content/results/$(basename "$f")" >/dev/null 2>&1 || echo "upload failed: $f"
done
echo "$(date +%H:%M) uploaded; running setup"
colab exec -s "$S" --timeout 3600 <<<'import subprocess; r = subprocess.run(["bash", "setup_colab.sh"], cwd="/content/exp", capture_output=True, text=True); print(r.stdout[-200:], r.stderr[-500:])' 2>&1 | tail -3
colab exec -s "$S" --timeout 600 -f tools/envinfo.py 2>/dev/null | grep -v "^\[colab\]" > /tmp/env.txt
[ -s /tmp/env.txt ] && mv /tmp/env.txt results/environment.txt && echo "$(date +%H:%M) environment recorded ($(wc -l < results/environment.txt) lines)"
echo "$(date +%H:%M) starting queue"
colab exec -s "$S" --timeout 86400 -f tools/runner.py
