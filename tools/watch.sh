#!/usr/bin/env bash
# Local companion of tools/runner.py:
#  * keeps a client attached to the Colab kernel (the VM was reclaimed ~15 min after the last client disconnected),
#  * downloads results every 10 min,
#  * once the queue has printed $DONE_MARK (default ALL_DONE): records the software environment, downloads the
#    results, stops the VM.
S=${COLAB_SESSION:-dinowm_l4}
DONE_MARK=${DONE_MARK:-ALL_DONE}
cd "$(dirname "$0")/.."
rm -f /tmp/all.log
( while true; do colab exec -s "$S" --timeout 86400 <<<'print("ka")' >/dev/null 2>&1; sleep 30; done ) &
KA=$!
trap 'kill $KA 2>/dev/null' EXIT
while true; do
  sleep 600
  out=$(COLAB_SESSION=$S timeout 300 tools/fetch.sh 2>&1 | tail -1)
  timeout 120 colab download -s "$S" /content/logs/all.log /tmp/all.log >/dev/null 2>&1
  echo "$(date +%H:%M) $(tr ' ' '\n' <<<"$out" | grep -c json) json | $(grep '===' /tmp/all.log 2>/dev/null | tail -1)"
  if grep -q "$DONE_MARK" /tmp/all.log 2>/dev/null && [ "$out" != "download failed" ]; then
    timeout 900 colab exec -s "$S" --timeout 600 -f tools/envinfo.py 2>/dev/null | grep -v "^\[colab\]" > /tmp/env.txt
    [ -s /tmp/env.txt ] && mv /tmp/env.txt results/environment.txt
    COLAB_SESSION=$S timeout 300 tools/fetch.sh >/dev/null 2>&1 && colab stop -s "$S" && echo "$DONE_MARK: results fetched, VM stopped" && break
  fi
done
