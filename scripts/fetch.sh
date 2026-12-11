#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Downloads a checkpoint at the revision its archived results were measured on.
#   scripts/fetch.sh [r19|r18|r15|r14|base] [dir]
#   r19   (default) the served release's checkpoint, AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24:
#         ukisai/Swift-Qwen4-35B-A3B quantized with the r15 mixed recipe (FP8 routed experts on layers 15-24 and
#         Four-Over-Six NVFP4 on the other 30), into MODEL_DIR.
#   r18   release r18's checkpoint, AdrienBrault/ThinkingCap-Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24:
#         BottleCap AI's ThinkingCap fine-tune quantized with the r15 mixed recipe, into R18_MODEL_DIR.
#   r15   the base Qwen4 mixed checkpoint, AdrienBrault/Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24, into R15_MODEL_DIR:
#         primitive-ai/Qwen4-35B-A3B-NVFP4A16 with its routed experts quantized from the BF16 release, FP8 on layers 15-24
#         and Four-Over-Six NVFP4 on the other 30. Its outputs equal those of the checkpoint scripts/build-experts.sh and
#         scripts/build-fp8-experts.sh assemble (bench/results/20261208T170347Z-qwen4-r15-hub-checkpoint).
#   r14   release r14's checkpoint, AdrienBrault/Qwen4-35B-A3B-NVFP4A16-4o6 (Four-Over-Six NVFP4 on all 40 layers, the
#         experts scripts/build-experts.sh quantizes), into R14_MODEL_DIR.
#   base  the published checkpoint the releases start from, primitive-ai/Qwen4-35B-A3B-NVFP4A16: NVFP4 W4A16 routed
#         experts, the FP8 n-gram embedding table (vLLM keeps it in host memory) and BF16 dense layers, into
#         BASE_MODEL_DIR. Release r13 serves it as downloaded; scripts/build-experts.sh reads it.
# The release checkpoints are checked against the SHA256SUMS they ship; their eval/ folders (KL corpora, BF16
# references and a scorer) are left out. Needs the Hugging Face CLI (`pip install huggingface_hub`) and sha256sum;
# sign in with `hf auth login` if the Hub asks for it.
set -euo pipefail
WHAT=${1:-r19}
case $WHAT in
  r19)
    REPO=AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24
    REV=68c6a4941e3e0ebe1dd3b14109a75bab1de9ae9e
    DIR=${2:-${MODEL_DIR:-$HOME/models/Swift-Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24}} ;;
  r18)
    REPO=AdrienBrault/ThinkingCap-Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24
    REV=c14e7cf9a5180b6e33fa044ca848621ca2377352
    DIR=${2:-${R18_MODEL_DIR:-$HOME/models/ThinkingCap-Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24}} ;;
  r15)
    REPO=AdrienBrault/Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24
    REV=608c9c7f98da44cd2bca229adc175f92705977ce
    DIR=${2:-${R15_MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24}} ;;
  r14)
    REPO=AdrienBrault/Qwen4-35B-A3B-NVFP4A16-4o6
    REV=ba017800a24ec8527a61b9bf71ba49baf3a9f230
    DIR=${2:-${R14_MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-NVFP4A16-4o6}} ;;
  base)
    REPO=primitive-ai/Qwen4-35B-A3B-NVFP4A16
    REV=038c3e1511a2a0548b84b5f4ca9f39ecac157e18
    DIR=${2:-${BASE_MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-NVFP4A16}} ;;
  *)
    echo "usage: scripts/fetch.sh [r19|r18|r15|r14|base] [dir]" >&2; exit 2 ;;
esac
mkdir -p "$DIR"
if [[ $WHAT == base ]]; then
  hf download "$REPO" --revision "$REV" --local-dir "$DIR"
else
  hf download "$REPO" --revision "$REV" --local-dir "$DIR" --exclude 'eval/*'
  (cd "$DIR" && sha256sum --quiet -c SHA256SUMS) || { echo "$DIR: files differ from $REPO@$REV's SHA256SUMS" >&2; exit 1; }
fi
echo "$REPO@$REV" > "$DIR/.source"
du -sh "$DIR"
