#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Downloads the checkpoint, primitive-ai/Qwen4-35B-A3B-NVFP4A16, at the revision every archived result was measured on:
# NVFP4 W4A16 routed experts, the FP8 n-gram embedding table (vLLM keeps it in host memory) and BF16 dense layers.
#   scripts/fetch.sh [dir]      (default: MODEL_DIR from the environment, else ~/models/...)
# Needs the Hugging Face CLI (`pip install huggingface_hub`); sign in with `hf auth login` if the Hub asks for it.
set -euo pipefail
REPO=primitive-ai/Qwen4-35B-A3B-NVFP4A16
REV=038c3e1511a2a0548b84b5f4ca9f39ecac157e18
DIR=${1:-${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-NVFP4A16}}
mkdir -p "$DIR"
hf download "$REPO" --revision "$REV" --local-dir "$DIR"
echo "$REPO@$REV" > "$DIR/.source"
du -sh "$DIR"
