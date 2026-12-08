#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Builds the checkpoint of release r15: release r14's checkpoint (scripts/build-experts.sh) with the routed experts of
# layers 15 to 24 in FP8 W8A8 instead of Four-Over-Six NVFP4: E4M3 weights with one FP32 scale per output channel and
# dynamic per-token FP8 activations, which tools/quant_fp8_experts.py quantizes from the BF16 release, Qwen/Qwen4-35B-A3B
# at a pinned revision, data-free. The other 30 layers keep r14's experts.
#   scripts/build-fp8-experts.sh    (R14_MODEL_DIR: r14's checkpoint; MODEL_DIR: the checkpoint to build)
# 1. Quantizes layers 15-24 into FP8_EXPERTS_DIR (default: MODEL_DIR-experts, beside MODEL_DIR). The BF16 experts are
#    read by HTTP range requests, one layer (1.5 GiB) at a time, 15 GiB in all, and not stored; the 10 shards take
#    7.5 GiB. A rerun skips the finished layers. On an 8-thread run (JOBS=8) each layer took about 5 s to read and 5 s
#    to quantize.
# 2. Compares the 10 shards with scripts/experts-r15-fp8.SHA256SUMS, the sums of this quantizer's output recorded on
#    2026-12-08 (bench/results/20261208T164832Z-qwen4-fp8-experts-check). Every step of the FP8 quantization is exact
#    per element, with no sum that a CPU or NumPy build could order differently, so a mismatch means other input bytes
#    or another quantizer; the script stops and names the shards, and ALLOW_MISMATCH=1 builds anyway, a checkpoint
#    that was not measured.
# 3. Assembles MODEL_DIR.new: every file of R14_MODEL_DIR as a hard link (a copy across filesystems), except the 10
#    expert shards, which are the new ones, and config.json, model.safetensors.index.json and .source, which are
#    rewritten: config.json declares two compressed-tensors groups, NVFP4 on the 30 other layers' experts and FP8 W8A8
#    on layers 15-24 (the layout of primitive-ai/Qwen4-35B-A3B-mixed-NVFP4-FP8, whose FP8 layers this quantizer
#    reproduces tensor for tensor), and the index maps the new shards' tensors. Checks the file list, the links, the
#    config outside its quantization_config, each layer's group, every indexed tensor's dtype and shape and the 10
#    shards' sha256, then moves it to MODEL_DIR. Nothing is written into R14_MODEL_DIR; replace MODEL_DIR with this
#    script, never edit a file in it (the hard links share files with r14's and the published checkpoint).
# Needs python3 with numpy (PYTHON), curl, and the Hugging Face Hub (the BF16 repository is not gated).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BF16_REPO=Qwen/Qwen4-35B-A3B
BF16_REV=e45bb9529f2e6c3f4c2c91984926a3e1619f296d
R14_SOURCE="primitive-ai/Qwen4-35B-A3B-NVFP4A16@038c3e1511a2a0548b84b5f4ca9f39ecac157e18 + routed experts of $BF16_REPO@$BF16_REV+46-mse11"
FP8_LAYERS=15-24
B=${R14_MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-NVFP4A16-4o6}
OUT=${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24}
WORK=${FP8_EXPERTS_DIR:-$OUT-experts}
SUMS=$ROOT/scripts/experts-r15-fp8.SHA256SUMS
PY=${PYTHON:-python3}

src=$(cat "$B/.source" 2>/dev/null || true)
if [[ $src != "$R14_SOURCE" ]]; then
    echo "$B/.source is not release r14's build: run scripts/build-experts.sh first (R14_MODEL_DIR)" >&2
    echo "  found:    ${src:-nothing}" >&2
    echo "  expected: $R14_SOURCE" >&2
    [[ ${ALLOW_MISMATCH:-0} == 1 && -n $src ]] || exit 1
fi
real() { "$PY" -I -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$1"; }
b=$(real "$B"); o=$(real "$OUT"); w=$(real "$WORK")
for x in "$o" "$w"; do
    [[ $x != "$b" && $x != "$b"/* && $b != "$x"/* ]] || { echo "$x overlaps R14_MODEL_DIR ($b)" >&2; exit 1; }
done
[[ $o != "$w" ]] || { echo "FP8_EXPERTS_DIR and MODEL_DIR must differ" >&2; exit 1; }

# 1. Quantize (resumable).
mkdir -p "$WORK"
if [[ ! -s $WORK/bf16-index.json ]]; then
    curl -fsSL -o "$WORK/bf16-index.json.tmp" "https://huggingface.co/$BF16_REPO/resolve/$BF16_REV/model.safetensors.index.json"
    mv "$WORK/bf16-index.json.tmp" "$WORK/bf16-index.json"
fi
"$PY" -I "$ROOT/tools/quant_fp8_experts.py" --repo "$BF16_REPO" --revision "$BF16_REV" --index "$WORK/bf16-index.json" \
    --out "$WORK" --layers "$FP8_LAYERS" --jobs "${JOBS:-4}"

# 2. Compare with the recorded sums.
mism=()
while read -r sum file; do
    [[ $(awk -v f="$file" '$2 == f {print $1}' "$WORK/SHA256SUMS") == "$sum" ]] || mism+=("$file")
done < "$SUMS"
EXPECT=$SUMS
if (( ${#mism[@]} )); then
    echo "${#mism[@]} of 10 FP8 expert shards differ from scripts/experts-r15-fp8.SHA256SUMS: ${mism[*]}" >&2
    [[ ${ALLOW_MISMATCH:-0} == 1 ]] || { echo "ALLOW_MISMATCH=1 builds the checkpoint anyway." >&2; exit 3; }
    EXPECT=$WORK/SHA256SUMS
fi

# 3. Assemble, check, move into place.
rm -rf "$OUT.new"
mkdir -p "$OUT.new"
shopt -s dotglob nullglob
fp8=$("$PY" -I -c 'import sys; a, b = sys.argv[1].split("-"); print(" ".join(f"experts-layer{L:02d}.safetensors" for L in range(int(a), int(b) + 1)))' "$FP8_LAYERS")
for f in "$B"/*; do
    n=${f##*/}
    case $n in .source | .cache | config.json | model.safetensors.index.json) continue ;; esac
    case " $fp8 " in *" $n "*) src=$WORK/$n ;; *) src=$f ;; esac
    if [[ -d $src ]]; then cp -al "$src" "$OUT.new/$n" 2>/dev/null || cp -a "$src" "$OUT.new/$n"
    else ln "$src" "$OUT.new/$n" 2>/dev/null || cp -p "$src" "$OUT.new/$n"; fi
done
"$PY" -I - "$OUT.new" "$B" "$WORK" "$EXPECT" "$FP8_LAYERS" <<'PY'
import hashlib, json, os, re, struct, sys
M, B, W, sums, spec = sys.argv[1:]
lo, hi = map(int, spec.split("-"))
S = list(range(lo, hi + 1))
R = [L for L in range(40) if L not in S]
shard = lambda L: f"experts-layer{L:02d}.safetensors"
FP8 = {shard(L) for L in S}
def hdr(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, 8 + n + max((v["data_offsets"][1] for v in h.values()), default=0)
def files(d):
    return sorted(os.path.relpath(os.path.join(r, f), d) for r, _, fs in os.walk(d) for f in fs)
proj = r"\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$"
# config.json: r14's (the published checkpoint's) with a two-group quantization_config, the layout and FP8 group of
# primitive-ai/Qwen4-35B-A3B-mixed-NVFP4-FP8 with the layer lists of this build.
cb = json.load(open(f"{B}/config.json"))
q = json.loads(json.dumps(cb["quantization_config"]))
q["format"] = "mixed-precision"
q["config_groups"] = {
    "group_0": dict(q["config_groups"]["group_0"], targets=[r"re:.*\.layers\.(" + "|".join(map(str, R)) + r")" + proj]),
    "group_1": {"targets": [r"re:.*\.layers\.(" + "|".join(map(str, S)) + r")" + proj],
                "weights": {"num_bits": 8, "type": "float", "strategy": "channel", "symmetric": True, "dynamic": False,
                            "observer": "minmax"},
                "input_activations": {"num_bits": 8, "type": "float", "strategy": "token", "symmetric": True,
                                      "dynamic": True, "observer": None},
                "output_activations": None, "format": "float-quantized"}}
cm = dict(cb, quantization_config=q)
json.dump(cm, open(f"{M}/config.json", "w"), indent=2, ensure_ascii=False)
# model.safetensors.index.json: r14's, the FP8 shards' tensors in place of their NVFP4 ones.
ib = json.load(open(f"{B}/model.safetensors.index.json"))
wm = {k: v for k, v in ib["weight_map"].items() if v not in FP8}
for L in S:
    wm.update({k: shard(L) for k in hdr(f"{W}/{shard(L)}")[0]})
im = dict(ib, weight_map=dict(sorted(wm.items())))
if "metadata" in im and "total_size" in im["metadata"]:
    im["metadata"] = dict(im["metadata"], total_size=sum(
        v["data_offsets"][1] - v["data_offsets"][0] for f in sorted(set(wm.values())) for v in hdr(f"{M}/{f}")[0].values()))
json.dump(im, open(f"{M}/model.safetensors.index.json", "w"), indent=2)
# Checks.
bad = []
want_files = sorted(f for f in files(B) if f not in (".source",) and not f.startswith(".cache/"))
if [f for f in files(M) if f != ".source"] != want_files:
    bad.append("file list differs from R14_MODEL_DIR's")
for f in ("config.json", "model.safetensors.index.json"):
    if os.stat(f"{M}/{f}").st_ino == os.stat(f"{B}/{f}").st_ino:
        bad.append(f"{f}: still a link to r14's")
strip = lambda c: {k: v for k, v in c.items() if k != "quantization_config"}
if strip(cm) != strip(cb):
    bad.append("config.json differs from r14's outside quantization_config")
for L in range(40):
    name = f"model.language_model.layers.{L}.mlp.experts.0.gate_proj"
    g = [any(re.fullmatch(t[3:], name) for t in q["config_groups"][k]["targets"]) for k in ("group_0", "group_1")]
    if g != [L in R, L in S]:
        bad.append(f"layer {L}: group_0 {g[0]}, group_1 {g[1]}")
FP8_SHAPES = {"gate_proj": [512, 2048], "up_proj": [512, 2048], "down_proj": [2048, 512]}
for f in sorted(set(wm.values())):
    hm, size = hdr(f"{M}/{f}")
    names = {k for k, v in wm.items() if v == f}
    if set(hm) != names or size != os.path.getsize(f"{M}/{f}"):
        bad.append(f"{f}: tensor set or size differs from the index")
    if f in FP8:
        L = int(f[13:15])
        want = {f"model.language_model.layers.{L}.mlp.experts.{e}.{p}.{t}": v for e in range(256) for p, s in FP8_SHAPES.items()
                for t, v in (("weight", ["F8_E4M3", s]), ("weight_scale", ["F32", [s[0], 1]]))}
        if set(hm) != set(want):
            bad.append(f"{f}: not layer {L}'s 256 experts x 6 FP8 tensors")
    else:
        want = {k: [v["dtype"], v["shape"]] for k, v in hdr(f"{B}/{f}")[0].items()}
    bad += [f"{f}: {k} dtype or shape" for k in sorted(names & set(hm)) if [hm[k]["dtype"], hm[k]["shape"]] != want.get(k)]
exp = dict(reversed(l.split()) for l in open(sums) if l.strip())
for f, s in sorted(exp.items()):
    h = hashlib.sha256()
    with open(f"{M}/{f}", "rb") as fh:
        while chunk := fh.read(1 << 24):
            h.update(chunk)
    if h.hexdigest() != s:
        bad.append(f"{f}: sha256 {h.hexdigest()} is not {s}")
print(f"{len(wm)} tensors in {len(set(wm.values()))} shards, FP8 layers {lo}-{hi}, {len(exp)} FP8 shards hashed:",
      "FAIL" if bad else "OK")
print(*bad[:10], sep="\n")
sys.exit(1 if bad or set(exp) != FP8 else 0)
PY
echo "$(cat "$B/.source"); FP8 W8A8 experts (channel scales) on layers $FP8_LAYERS of $BF16_REPO@$BF16_REV+fp8-channel$( (( ${#mism[@]} )) && echo ' (not the r15 build)')" > "$OUT.new/.source"
rm -rf "$OUT.old"
if [[ -e $OUT ]]; then mv "$OUT" "$OUT.old"; fi
mv "$OUT.new" "$OUT"
rm -rf "$OUT.old"
echo "built $OUT: $(cat "$OUT/.source")"
echo "serve it with MODEL_DIR=$OUT scripts/serve.sh; $WORK holds the quantizer's report and can be removed"
