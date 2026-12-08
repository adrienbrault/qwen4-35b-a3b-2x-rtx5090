# SPDX-License-Identifier: MIT
"""The routed-expert shards of primitive-ai/Qwen4-35B-A3B-NVFP4A16 (experts-layerNN.safetensors, compressed-tensors
NVFP4A16), for tools/quant_nvfp4_experts.py: their tensor names, dtypes and shapes, the E4M3 and E2M1 value tables, a
dequantizer, a plain safetensors writer and reader, and a reader of the source checkpoint's tensors, local or by HTTP
range requests to the Hugging Face Hub. Needs numpy only (and curl for remote reads).

Per expert e of layer L and projection p (gate_proj, up_proj, down_proj), three tensors named
model.language_model.layers.<L>.mlp.experts.<e>.<p>.{weight_packed, weight_scale, weight_global_scale}:
  weight_packed        U8 [rows, cols / 2], two E2M1 elements per byte, the low nibble holding the even element;
  weight_scale         F8_E4M3 [rows, cols / 16], one block scale per 16 elements along the input dimension;
  weight_global_scale  F32 [1]; the weight is E2M1 * E4M3 / global.
vLLM runs gate and up as one fused w13 GEMM on one global scale, so gate and up must carry the same value.
"""
import json, os, struct, subprocess, hashlib
import numpy as np

PROJ = ("gate_proj", "up_proj", "down_proj")
# [rows, cols / 2] of weight_packed and [rows, cols / 16] of weight_scale, as in the published checkpoint's shards.
OURS = {"gate_proj": ([512, 1024], [512, 128]), "up_proj": ([512, 1024], [512, 128]), "down_proj": ([2048, 256], [2048, 32])}
N_EXP, N_LAYERS = 256, 40


def spec(p):
    return {"weight_packed": ("U8", OURS[p][0]), "weight_scale": ("F8_E4M3", OURS[p][1]), "weight_global_scale": ("F32", [1])}


def expert_prefix(layer, e):
    return f"model.language_model.layers.{layer}.mlp.experts.{e}."


def _e4m3():
    v = np.empty(256)
    for c in range(256):
        e, m = (c >> 3) & 15, c & 7
        x = m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        v[c] = -x if c >> 7 else x
    v[0x7F] = v[0xFF] = np.nan
    return v


E4M3 = _e4m3()
POS = E4M3[:0x7F]  # codes 0..126 = 0 .. 448, strictly increasing
FP4 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])


def e4m3_round(x):
    """Nearest E4M3 codes for x >= 0 (ties to even, saturating at 448): (codes, saturated, nonzero rounded to 0)."""
    x = np.asarray(x, np.float64)
    xc = np.minimum(x, 448.0)
    hi = np.searchsorted(POS, xc).clip(0, 126)
    lo = (hi - 1).clip(0, 126)
    dlo, dhi = xc - POS[lo], POS[hi] - xc
    code = np.where((dhi < dlo) | ((dhi == dlo) & (hi % 2 == 0)), hi, lo).astype(np.uint8)
    return code, int((x > 448).sum()), int(((x > 0) & (code == 0)).sum())


def dequant(pk, sc, s2):
    """float64 weight [rows, 2 * cols] from packed U8 [rows, cols], E4M3 codes [rows, 2 * cols / 16], scalar s2."""
    w = np.empty((pk.shape[0], pk.shape[1] * 2))
    w[:, 0::2], w[:, 1::2] = FP4[pk & 15], FP4[pk >> 4]
    return (w.reshape(w.shape[0], -1, 16) * E4M3[sc][..., None] * float(s2)).reshape(w.shape)


def ct_tensors(layer, e, res):
    """(name, dtype, shape, bytes) of one expert in the published checkpoint's names, dtypes and shapes."""
    t = []
    for p in PROJ:
        pk, codes, g = res[p]
        assert list(pk.shape) == OURS[p][0] and list(codes.shape) == OURS[p][1], (p, pk.shape, codes.shape)
        data = {"weight_packed": pk.tobytes(), "weight_scale": codes.tobytes(), "weight_global_scale": np.array([g], "<f4").tobytes()}
        t += [(f"{expert_prefix(layer, e)}{p}.{k}", dt, shape, data[k]) for k, (dt, shape) in spec(p).items()]
    return t


def write_st(path, tensors):
    """Plain safetensors: u64 header length, JSON header padded to 8 bytes, data in header order. -> (sha256, bytes)."""
    hdr, off = {"__metadata__": {"format": "pt"}}, 0
    for name, dt, shape, data in tensors:
        assert dt != "F32" or off % 4 == 0
        hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    h = hashlib.sha256()
    with open(path, "wb") as f:
        for chunk in (struct.pack("<Q", len(hb)), hb, *(t[3] for t in tensors)):
            f.write(chunk)
            h.update(chunk)
    return h.hexdigest(), 8 + len(hb) + off


def read_st(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr, data = json.loads(f.read(n)), f.read()
    hdr.pop("__metadata__", None)
    return {k: (v["dtype"], v["shape"], data[v["data_offsets"][0]:v["data_offsets"][1]]) for k, v in hdr.items()}


class Source:
    """A safetensors checkpoint by its index: a.local (a directory holding the shards) or a.repo at a.revision on the
    Hugging Face Hub, read by curl range requests (retried, length-checked), with a.index its model.safetensors.index.json."""

    def __init__(self, a):
        self.a, self.hdr = a, {}
        self.wm = json.load(open(a.index or os.path.join(a.local, "model.safetensors.index.json")))["weight_map"]

    def raw(self, shard, a, b):  # bytes [a, b)
        if self.a.local:
            with open(os.path.join(self.a.local, shard), "rb") as f:
                f.seek(a)
                d = f.read(b - a)
            if len(d) == b - a:
                return d
            raise IOError(f"{shard}: short read at {a}")
        url = f"https://huggingface.co/{self.a.repo}/resolve/{self.a.revision}/{shard}"
        for _ in range(5):
            r = subprocess.run(["curl", "-sSfL", "--retry", "5", "--retry-all-errors", "-m", "900", "-r", f"{a}-{b - 1}", url],
                               capture_output=True)
            if r.returncode == 0 and len(r.stdout) == b - a:
                return r.stdout
        raise IOError(f"{url} bytes {a}-{b - 1}: rc={r.returncode}, got {len(r.stdout)}")

    def header(self, shard):
        if shard not in self.hdr:
            n = struct.unpack("<Q", self.raw(shard, 0, 8))[0]
            self.hdr[shard] = (8 + n, json.loads(self.raw(shard, 8, 8 + n)))
        return self.hdr[shard]
