#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Downloads RadixArk's DFlash2 drafter for Qwen4-35B-A3B at the revision every archived result was measured on, and
# checks its weights by SHA-256. Five BF16 layers; it drafts a block of tokens from the target's hidden states and
# borrows the target's embedding and lm_head. The target verifies every drafted token.
#   scripts/fetch-dflash2.sh [dir]      (default: DRAFT_DIR from the environment, else ~/models/...)
set -euo pipefail
REPO=RadixArk/Qwen4-35B-A3B-Dflash2
REV=cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
SHA=50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d   # model.safetensors (its Hugging Face LFS oid)
DIR=${1:-${DRAFT_DIR:-$HOME/models/Qwen4-35B-A3B-Dflash2}}
mkdir -p "$DIR"
hf download "$REPO" --revision "$REV" --local-dir "$DIR"
if command -v sha256sum >/dev/null; then
  echo "$SHA  $DIR/model.safetensors" | sha256sum -c -
else
  echo "$SHA  $DIR/model.safetensors" | shasum -a 256 -c -
fi
echo "$REPO@$REV" > "$DIR/.source"
du -sh "$DIR"
