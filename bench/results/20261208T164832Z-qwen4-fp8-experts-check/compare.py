# SPDX-License-Identifier: MIT
# compare.py <ours.safetensors> <theirs.safetensors> <layer> <theirs' sha256 as the Hub lists it>
# Compares a shard of tools/quant_fp8_experts.py with the same layer's shard of
# primitive-ai/Qwen4-35B-A3B-mixed-NVFP4-FP8 tensor for tensor: name, dtype, shape and the sha256 of each tensor's bytes.
# Prints one JSON line. Standard library only.
import hashlib, json, os, struct, sys
ours, theirs, L, hub = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
def tensors(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        meta = h.pop("__metadata__", None)
        out = {}
        for k, v in sorted(h.items()):
            a, b = v["data_offsets"]
            f.seek(8 + n + a)
            out[k] = (v["dtype"], v["shape"], hashlib.sha256(f.read(b - a)).hexdigest())
    return out, meta, n
def fsha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while c := f.read(1 << 24):
            h.update(c)
    return h.hexdigest()
to, mo, no = tensors(ours)
tt, mt, nt = tensors(theirs)
ft = fsha(theirs)
print(json.dumps({"layer": L, "tensors_ours": len(to), "tensors_theirs": len(tt), "names_equal": set(to) == set(tt),
                  "tensors_equal": sum(1 for k in to if tt.get(k) == to[k]),
                  "file_sha256_ours": fsha(ours), "file_sha256_theirs": ft, "theirs_matches_hub": ft == hub,
                  "bytes_ours": os.path.getsize(ours), "bytes_theirs": os.path.getsize(theirs),
                  "header_bytes_ours": no, "header_bytes_theirs": nt, "metadata_ours": mo, "metadata_theirs": mt}),
      flush=True)
