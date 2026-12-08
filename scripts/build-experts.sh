#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Builds the checkpoint of release r14: the published checkpoint (primitive-ai/Qwen4-35B-A3B-NVFP4A16, scripts/fetch.sh base)
# with its 40 routed-expert shards replaced by shards that tools/quant_nvfp4_experts.py quantizes from the BF16 release,
# Qwen/Qwen4-35B-A3B at a pinned revision: Four-Over-Six block scales with an 11-step clipping search, data-free.
# Release r15's checkpoint (scripts/build-fp8-experts.sh) is built from this one, which also serves r14 again.
#   scripts/build-experts.sh    (BASE_MODEL_DIR: the fetched checkpoint; R14_MODEL_DIR: the checkpoint to build)
# 1. Quantizes into EXPERTS_DIR (default: R14_MODEL_DIR-experts, beside it). The BF16 experts are read by HTTP range
#    requests, one layer (1.5 GiB) at a time, 60 GiB in all, and not stored; the 40 shards take 16.9 GiB. A rerun skips
#    the finished layers. The r14 build spent about 5 min reading and 36 min quantizing with 4 threads (JOBS).
# 2. Compares the 40 shards with scripts/experts-r14.SHA256SUMS, those of the r14 build. numpy adds each block's float32
#    error in an order that can depend on the CPU and the numpy build, so a near-tie between two block-scale candidates
#    can resolve the other way; the build has not been repeated on another machine. On a mismatch the script stops and
#    names the shards; ALLOW_MISMATCH=1 builds anyway, a checkpoint that differs from r14's and was not measured.
# 3. Assembles R14_MODEL_DIR.new: every file of BASE_MODEL_DIR except the 40 expert shards, as hard links (copies across
#    filesystems), and the 40 quantized shards; checks every tensor of the index for the published dtype and shape and
#    the 40 shards' sha256; writes .source; then moves it to R14_MODEL_DIR. Nothing is written into BASE_MODEL_DIR. The
#    hard links share files with it: replace R14_MODEL_DIR with this script, never edit a file in it.
# Needs python3 with numpy (PYTHON), curl, and the Hugging Face Hub (the BF16 repository is not gated).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BF16_REPO=Qwen/Qwen4-35B-A3B
BF16_REV=e45bb9529f2e6c3f4c2c91984926a3e1619f296d
BASE_SOURCE=primitive-ai/Qwen4-35B-A3B-NVFP4A16@038c3e1511a2a0548b84b5f4ca9f39ecac157e18
BASE=${BASE_MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-NVFP4A16}
OUT=${R14_MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-NVFP4A16-4o6}
WORK=${EXPERTS_DIR:-$OUT-experts}
SUMS=$ROOT/scripts/experts-r14.SHA256SUMS
PY=${PYTHON:-python3}

[[ $(cat "$BASE/.source" 2>/dev/null) == "$BASE_SOURCE" ]] \
    || { echo "$BASE/.source does not name $BASE_SOURCE: run scripts/fetch.sh base first (BASE_MODEL_DIR)" >&2; exit 1; }
real() { "$PY" -I -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$1"; }
b=$(real "$BASE"); o=$(real "$OUT"); w=$(real "$WORK")
for x in "$o" "$w"; do
    [[ $x != "$b" && $x != "$b"/* && $b != "$x"/* ]] || { echo "$x overlaps BASE_MODEL_DIR ($b)" >&2; exit 1; }
done
[[ $o != "$w" ]] || { echo "EXPERTS_DIR and R14_MODEL_DIR must differ" >&2; exit 1; }

# 1. Quantize (resumable).
mkdir -p "$WORK"
if [[ ! -s $WORK/bf16-index.json ]]; then
    curl -fsSL -o "$WORK/bf16-index.json.tmp" "https://huggingface.co/$BF16_REPO/resolve/$BF16_REV/model.safetensors.index.json"
    mv "$WORK/bf16-index.json.tmp" "$WORK/bf16-index.json"
fi
"$PY" -I "$ROOT/tools/quant_nvfp4_experts.py" --repo "$BF16_REPO" --revision "$BF16_REV" --index "$WORK/bf16-index.json" \
    --out "$WORK" --method 46 --mse-steps 11 --jobs "${JOBS:-4}"

# 2. Compare with the r14 build.
mism=()
while read -r sum file; do
    [[ $(awk -v f="$file" '$2 == f {print $1}' "$WORK/SHA256SUMS") == "$sum" ]] || mism+=("$file")
done < "$SUMS"
EXPECT=$SUMS
if (( ${#mism[@]} )); then
    echo "${#mism[@]} of 40 expert shards differ from release r14's (scripts/experts-r14.SHA256SUMS): ${mism[*]}" >&2
    echo "numpy adds each block's float32 error in an order that can depend on the CPU and the numpy build, so a near-tie" \
        "between two block-scale candidates can resolve the other way. These shards are a Four-Over-Six quantization of" \
        "the same weights, not the bytes r14 was measured with." >&2
    [[ ${ALLOW_MISMATCH:-0} == 1 ]] || { echo "ALLOW_MISMATCH=1 builds the checkpoint anyway." >&2; exit 3; }
    EXPECT=$WORK/SHA256SUMS
fi

# 3. Assemble, check, move into place.
rm -rf "$OUT.new"
mkdir -p "$OUT.new"
shopt -s dotglob nullglob
for f in "$BASE"/*; do
    n=${f##*/}
    case $n in
        .source | .cache) continue ;;
        experts-layer[0-3][0-9].safetensors) src=$WORK/$n ;;
        *) src=$f ;;
    esac
    if [[ -d $src ]]; then cp -al "$src" "$OUT.new/$n" 2>/dev/null || cp -a "$src" "$OUT.new/$n"
    else ln "$src" "$OUT.new/$n" 2>/dev/null || cp -p "$src" "$OUT.new/$n"; fi
done
"$PY" -I - "$OUT.new" "$BASE" "$EXPECT" <<'PY'
import hashlib, json, os, struct, sys
M, B, sums = sys.argv[1:]
def hdr(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, 8 + n + max((v["data_offsets"][1] for v in h.values()), default=0)
wm, bad = json.load(open(f"{M}/model.safetensors.index.json"))["weight_map"], []
for f in sorted(set(wm.values())):
    (hm, size), (hb, _) = hdr(f"{M}/{f}"), hdr(f"{B}/{f}")
    names = {k for k, v in wm.items() if v == f}
    if set(hm) != names or size != os.path.getsize(f"{M}/{f}"):
        bad.append(f"{f}: tensor set or size differs from the index")
    bad += [f"{f}: {k} dtype or shape" for k in sorted(names & set(hm)) if [hm[k]["dtype"], hm[k]["shape"]] != [hb[k]["dtype"], hb[k]["shape"]]]
want = dict(reversed(l.split()) for l in open(sums) if l.strip())
for f, s in sorted(want.items()):
    h = hashlib.sha256()
    with open(f"{M}/{f}", "rb") as fh:
        while chunk := fh.read(1 << 24):
            h.update(chunk)
    if h.hexdigest() != s:
        bad.append(f"{f}: sha256 {h.hexdigest()} is not {s}")
print(f"{len(wm)} tensors in {len(set(wm.values()))} shards, {len(want)} expert shards hashed:", "FAIL" if bad else "OK")
print(*bad[:10], sep="\n")
sys.exit(1 if bad or len(want) != 40 else 0)
PY
tag=$("$PY" -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["source"])' "$WORK/report.json")
echo "$BASE_SOURCE + routed experts of $tag$( (( ${#mism[@]} )) && echo ' (not the r14 build)')" > "$OUT.new/.source"
rm -rf "$OUT.old"
if [[ -e $OUT ]]; then mv "$OUT" "$OUT.old"; fi
mv "$OUT.new" "$OUT"
rm -rf "$OUT.old"
echo "built $OUT: $(cat "$OUT/.source")"
echo "release r14: serve it with MODEL_DIR=$OUT scripts/serve.sh; scripts/build-fp8-experts.sh builds release r15 from it; $WORK holds the quantizer's report and can be removed"
