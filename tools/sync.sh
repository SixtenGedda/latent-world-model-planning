#!/usr/bin/env bash
# Upload exp/ to the Colab VM.  Usage: tools/sync.sh [session]
S=${1:-dinowm}
cd "$(dirname "$0")/.."
echo 'import os; os.makedirs("/content/exp", exist_ok=True)' | colab exec -s "$S" >/dev/null 2>&1
for f in exp/*.py exp/*.sh; do colab upload -s "$S" "$f" "/content/exp/$(basename "$f")" 2>&1 | grep -i "fail\|error"; done
true
