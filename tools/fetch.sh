#!/usr/bin/env bash
# Download /content/results.tgz (packed on the VM by run_all.sh after every run) and extract to ./results, ./logs.
# Uses only the contents API, so it works while the kernel is busy running the queue.
S=${COLAB_SESSION:-dinowm}
cd "$(dirname "$0")/.."
colab download -s "$S" /content/results.tgz /tmp/results.tgz >/dev/null 2>&1 || { echo "download failed"; exit 1; }
tar xzf /tmp/results.tgz -C . && ls results | grep json | tr '\n' ' '; echo
