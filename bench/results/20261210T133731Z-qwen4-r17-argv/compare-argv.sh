#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Offline argv comparison for release r17: no GPU, no Docker. Each launcher runs with a stub `docker` first on PATH
# that answers `docker image inspect` with a given image ID and version label and prints the `docker run` argv, one
# argument per line. Host paths become <CACHE_ROOT>, <MODEL_DIR>, <DRAFT_DIR> and <SPARSE_Q>.
#   (a) scripts/serve.sh for image 2926befc labelled r17 against the measurement host's launcher for the same image
#       (label main-168833ef85), less that launcher's eight sparse-q file mounts (r17 bakes the files into the image).
#       Docker options are compared in order; engine arguments as flag groups (flag and its values), sorted by flag
#       with repeated flags in their order, because vLLM's parser does not depend on the order of distinct flags.
#       The r17 engine arguments are also checked against the non-default args the served engine logged at boot
#       (served-engine-args-line.txt, 2026-12-10).
#   (b) scripts/serve.sh before (git revision, default 1ceb119) and after the r17 change, for images labelled r16,
#       r13, r6 and r5: the argv must be identical.
# Usage, from the repository: bash bench/results/<this dir>/compare-argv.sh <host launcher> [<revision>] > compare.txt
set -euo pipefail
HOST=$1
BEFORE=${2:-1ceb119}
DIR=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$DIR" rev-parse --show-toplevel)
T=$(mktemp -d "${TMPDIR:-/tmp}/r17-argv.XXXXXX")
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/bin" "$T/home"
cat > "$T/bin/docker" <<'STUB'
#!/usr/bin/env bash
case $1 in
  image) if [[ $4 == '{{.Id}}' ]]; then echo "$STUB_ID"; else echo "$STUB_VERSION"; fi ;;
  run) shift; printf '%s\n' "$@" ;;
  *) echo "stub docker: unexpected: $*" >&2; exit 1 ;;
esac
STUB
chmod +x "$T/bin/docker"
MEASURED=sha256:2926befc5e73365794ea20cd7288942fc8ba09117b001264ca2ec9b0c43d6ed1

# public <launcher> <image ID> <label> <out>
public() {
  env -i PATH="$T/bin:$PATH" HOME="$T/home" STUB_ID="$2" STUB_VERSION="$3" QWEN4_IMAGE="$2" \
    CACHE_ROOT="$T/cache" MODEL_DIR="$T/model" DRAFT_DIR="$T/draft" bash "$1" 2>/dev/null \
    | sed -e "s|$T/cache|<CACHE_ROOT>|g" -e "s|$T/model|<MODEL_DIR>|g" -e "s|$T/draft|<DRAFT_DIR>|g" > "$4"
}

# The host launcher with its host root moved under $T, and its digest-named sparse-q copy made from this repository's.
sed "s|/srv/qwen5090|$T/srv|g" "$HOST" > "$T/host-serve.sh"
SQ=$T/srv/qwen4-35b/overlay/sparse-q-50101af8f30bd8bd
mkdir -p "$SQ"
cp -R "$REPO/docker/overlay/r17-sparse-q/." "$SQ/"
env -i PATH="$T/bin:$PATH" HOME="$T/home" STUB_ID="$MEASURED" STUB_VERSION=main-168833ef85 QWEN4_IMAGE="$MEASURED" \
  bash "$T/host-serve.sh" 2>/dev/null \
  | sed -e "s|$SQ|<SPARSE_Q>|g" -e "s|$T/srv/cache/day0/qwen4-35b|<CACHE_ROOT>|g" \
        -e "s|$T/srv/fast/models/qwen4-35b-a3b-nvfp4a16-p10|<MODEL_DIR>|g" \
        -e "s|$T/srv/fast/models/qwen4-35b-a3b-dflash2|<DRAFT_DIR>|g" > "$DIR/argv-host-2926befc.txt"
public "$REPO/scripts/serve.sh" "$MEASURED" r17 "$DIR/argv-public-r17.txt"

ra=0
python3 -I - "$DIR" "$MEASURED" <<'PY' || ra=$?
import ast, difflib, json, re, sys
d, image = sys.argv[1], sys.argv[2]
host = open(f"{d}/argv-host-2926befc.txt").read().splitlines()
pub = open(f"{d}/argv-public-r17.txt").read().splitlines()

def split(argv):
    i = argv.index(image)
    return argv[:i], argv[i + 1:]

def drop_sparse_q(opts):
    out, dropped, i = [], 0, 0
    while i < len(opts):
        if opts[i] == "-v" and i + 1 < len(opts) and opts[i + 1].startswith("<SPARSE_Q>/"):
            dropped, i = dropped + 1, i + 2
            continue
        out.append(opts[i])
        i += 1
    return out, dropped

def groups(engine):
    out = [[engine[0]]]
    for a in engine[1:]:
        if a.startswith("--"):
            out.append([a])
        else:
            out[-1].append(a)
    return [out[0]] + sorted(out[1:], key=lambda g: g[0])

def diff(a, b, x, y):
    return "\n".join(difflib.unified_diff(a, b, x, y, lineterm="", n=1)) or "(none)"

ho, he = split(host)
po, pe = split(pub)
ho2, dropped = drop_sparse_q(ho)
print("== (a) scripts/serve.sh @ r17 against the host launcher @ main-168833ef85, image", image[:19])
print(f"host launcher: {dropped} sparse-q mounts dropped (expected 8)")
same_opts = ho2 == po
print("docker options, in order:", "identical" if same_opts else "DIFFER")
if not same_opts:
    print(diff(ho2, po, "host", "public"))
same_engine = groups(he) == groups(pe)
print("engine arguments as flag groups:", "identical" if same_engine else "DIFFER")
if not same_engine:
    print(diff(sum(groups(he), []), sum(groups(pe), []), "host", "public"))
print("engine argument order (expected difference: the two launchers list the same flags in another order):")
print(diff(he, pe, "host", "public"))
print("expected difference in the docker options (the host launcher's sparse-q mounts):")
print(diff(ho, po, "host", "public"))

# The served engine's logged non-default args against the public r17 engine arguments.
line = open(f"{d}/served-engine-args-line.txt").read().split("non-default args: ", 1)[1]
head, _, attention = line.partition(", 'attention_config': AttentionConfig(")
live = ast.literal_eval(head + "}")
print("== served engine (boot log, 2026-12-10) against scripts/serve.sh @ r17")
checks = []
flags = groups(pe)[1:]
# The first --speculative-config (MTP) is overridden by the second (DFlash2); vLLM logs the last one.
flags = [g for i, g in enumerate(flags) if g[0] != "--speculative-config" or g[0] not in [h[0] for h in flags[i + 1:]]]
for g in flags:
    flag, values = g[0], g[1:]
    key = flag[2:].split(".")[0].replace("-", "_")
    if key == "attention_config":
        field, value = flag.split(".", 1)[1], values[0]
        good = f"{field}='{value}'" in attention
    elif not values:
        good = live.get(key) is True
    else:
        want = live.get(key)
        try:
            got = json.loads(values[0])
        except ValueError:
            got = values[0]
        good = got == want or [got] == want
    checks.append((flag, good))
    if not good:
        print(f"{flag} {' '.join(values)}: DIFFERS from the live value {live.get(key)!r}")
keys = {f[2:].split(".")[0].replace("-", "_") for f, _ in checks}
extra = sorted(set(live) - keys - {"model", "model_tag"})
print(f"{sum(g for _, g in checks)} of {len(checks)} engine flags (the MTP --speculative-config, overridden, left out)",
      "equal the live non-default args;",
      f"live args without a flag: {extra or 'none'}; positional model {live.get('model')!r}")
print("live speculative_config:", json.dumps(live["speculative_config"]))
live_ok = all(g for _, g in checks) and not extra and live.get("model") == pe[0]
ok = dropped == 8 and same_opts and same_engine and live_ok
print("verdict (a):", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY

echo "== (b) scripts/serve.sh before ($BEFORE) and after, older images"
git -C "$REPO" show "$BEFORE:scripts/serve.sh" > "$T/before.sh"
rb=0
for v in r16 r13 r6 r5; do
  id=sha256:$(printf 'qwen4-%s' "$v" | shasum -a 256 | cut -c1-64)
  public "$T/before.sh" "$id" "$v" "$T/before-$v.txt"
  public "$REPO/scripts/serve.sh" "$id" "$v" "$T/after-$v.txt"
  if cmp -s "$T/before-$v.txt" "$T/after-$v.txt"; then
    echo "$v: identical ($(wc -l < "$T/after-$v.txt" | tr -d ' ') arguments)"
  else
    echo "$v: DIFFER"; diff "$T/before-$v.txt" "$T/after-$v.txt" || true; rb=1
  fi
done
cp "$T/after-r16.txt" "$DIR/argv-public-r16.txt"
echo "verdict (b): $([[ $rb == 0 ]] && echo PASS || echo FAIL)"
exit $(( ra || rb ))
