#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Repeat docker/Dockerfile's build-time overlay checks without Docker or the base images.

    python3 scripts/check-overlay.py

Stages r4 to r16 build on one image: for each stage in order, the stage's `COPY overlay/...` sources go to their paths
under a scratch copy of the image's vllm package directory (a later stage overwrites an earlier file, as in the image;
a directory COPY lands under /usr/local/share/flan-qwen4/ and its RUN line installs the files its SHA256SUMS lists);
then the checks of the stage's RUN line run on them: `sha256sum -c` on the stage's SHA256SUMS from inside that
directory, an inline `echo "<sha256>  <file>" | sha256sum -c` on a file the stage copies outside the package,
`ast.parse` on the listed files and every `grep -q` marker. The last check of each RUN line, `import vllm`, needs the
base image and is not repeated.
r17 builds on another image (a vLLM wheel over a nightly image) with an installer written in Python; check_r17 replays
that installer on the overlay/r17 groups in the Dockerfile's order and compares the result with the measured image's
record, overlay/r17/SHA256SUMS-main, then installs overlay/r17-sparse-q over it. The wheel's own files, the Cake
manifest and the bounded top-k compile need the base image and are checked at build time only.
Exits 1 at the first failing stage. Stdlib only, plus sha256sum (or shasum -a 256) and grep.
"""
import ast
import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docker")
SHARE = "/usr/local/share/flan-qwen4/"
SITE = PurePosixPath("/usr/local/lib/python3.14/dist-packages")


def instructions(path):
    """Dockerfile instructions with continuation lines joined and comments dropped."""
    out, cur = [], ""
    for line in open(path):
        s = line.rstrip("\n")
        if not cur and s.lstrip().startswith("#"):
            continue
        if s.endswith("\\"):
            cur += s[:-1] + " "
            continue
        cur += s
        if cur.strip():
            out.append(cur.strip())
        cur = ""
    return out


def sha256_check(sums, cwd, quiet=False):
    tool = ["sha256sum", "-c"] if shutil.which("sha256sum") else ["shasum", "-a", "256", "-c"]
    r = subprocess.run(tool + ["--quiet"] * quiet + [sums], cwd=cwd, capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    return r.returncode == 0


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run_step(cmd, tree, share, work, var):
    """One `&&`-separated command of an r4-r16 RUN line; returns whether it passed."""
    for name, value in var.items():
        cmd = cmd.replace(f"${name}", value)
    m = re.fullmatch(r'while read -r h p; do install -m 0644 "(\S+)/\$p" "\$p"; done < "(\S+)"', cmd)
    if m:
        src = os.path.join(share, m.group(1)[len(SHARE):])
        listed = [line.split()[1] for line in open(os.path.join(share, m.group(2)[len(SHARE):]))]
        for rel in listed:
            os.makedirs(os.path.dirname(os.path.join(tree, rel)), exist_ok=True)
            shutil.copyfile(os.path.join(src, rel), os.path.join(tree, rel))
        print(f"install: {len(listed)} files from {m.group(1)}")
        return True
    m = re.fullmatch(r'for g in ([^;]+); do grep -rq "\$g" (\S+) \|\| exit 1; done', cmd)
    if m:
        ok = True
        for g in m.group(1).split():
            r = subprocess.run(["grep", "-rq", g, os.path.join(share, m.group(2)[len(SHARE):])])
            print(f"grep -rq {g!r} {m.group(2)}: {'found' if r.returncode == 0 else 'MISSING'}")
            ok &= r.returncode == 0
        return ok
    m = re.search(r"""\$\(awk '\{print \$2\}' "(\S+)"\)""", cmd)
    if m:
        listed = [line.split()[1] for line in open(os.path.join(share, m.group(1)[len(SHARE):]))]
        cmd = cmd.replace(m.group(0), " ".join(shlex.quote(p) for p in listed))
    argv = shlex.split(cmd)
    if argv[:2] == ["cd", "${V}"]:
        return True
    if len(argv) == 1 and re.fullmatch(r"[A-Z]+=\S+", argv[0]):
        name, value = argv[0].split("=", 1)
        var[name] = value
        return True
    if argv[:2] == ["sha256sum", "-c"]:
        print(f"sha256sum -c {argv[2]}")
        return sha256_check(os.path.join(share, argv[2][len(SHARE):]), tree)
    if argv[0] == "echo" and argv[2:] == ["|", "sha256sum", "-c"]:
        digest, path = argv[1].split()
        print(f"sha256sum -c (inline) {path}")
        inline = os.path.join(work, "inline.sha256")
        with open(inline, "w") as f:
            f.write(f"{digest}  {path[len(SHARE):]}\n")
        return sha256_check(inline, share)
    if argv[:2] == ["python3", "-c"] and argv[2].startswith("import ast"):
        for f in argv[3:]:
            ast.parse(open(os.path.join(tree, f)).read(), f)
        print(f"ast.parse: {len(argv) - 3} files parse")
        return True
    if argv[:2] == ["grep", "-q"]:
        r = subprocess.run(["grep", "-q", argv[2], argv[3]], cwd=tree)
        print(f"grep -q {argv[2]!r} {argv[3]}: {'found' if r.returncode == 0 else 'MISSING'}")
        return r.returncode == 0
    if argv[:2] == ["python3", "-c"] and "import vllm" in argv[2]:
        print("import vllm: needs the base image, not repeated here")
        return True
    raise SystemExit(f"unrecognised RUN step {cmd!r}")


def installer(text):
    """The r17 stage's installer: its group order and markers, read from the Dockerfile's Python heredoc."""
    m = re.search(r"^FROM r17-engine AS r17\n.*?python3 -I - <<'PY'\n(.*?)\nPY\n", text, re.S | re.M)
    if not m:
        raise SystemExit("r17: installer heredoc not found")
    lists, markers = {}, None
    for node in ast.walk(ast.parse(m.group(1))):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in ("base", "optional"):
            lists[node.targets[0].id] = ast.literal_eval(node.value)
        if isinstance(node, ast.For) and isinstance(node.target, ast.Tuple) and \
                [getattr(e, "id", None) for e in node.target.elts] == ["marker", "rel"]:
            markers = ast.literal_eval(node.iter)
    return lists["base"], lists["optional"], markers


def check_r17(text, work):
    """Replay r17's installer, compare with SHA256SUMS-main, then install and check overlay/r17-sparse-q."""
    print("== stage r17")
    r17, sq = Path(ROOT) / "overlay/r17", Path(ROOT) / "overlay/r17-sparse-q"
    print("sha256sum --quiet -c overlay/r17/SHA256SUMS")
    if not sha256_check("SHA256SUMS", r17, quiet=True):
        return False
    base, optional, markers = installer(text)
    print(f"groups: {len(base)} base, then {' '.join(optional)}")
    entries = [line.split() for line in (r17 / "SHA256SUMS").read_text().splitlines()]
    v, share = SITE / "vllm", PurePosixPath(SHARE.rstrip("/"))
    tree = Path(work) / "r17"
    installed = {}
    for group in [*base, *optional]:
        for digest, path in entries:
            stage, rel = path.split("/", 1)
            if stage != group:
                continue
            data = (r17 / path).read_bytes()
            assert sha(data) == digest, path
            dest = (share if rel == "pcie-ar-r9.json" else v) / rel
            installed[dest] = digest
            out = tree / dest.relative_to("/")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            if rel.endswith(".py"):
                compile(data, str(dest), "exec")
    print(f"installed {len(installed)} files; every .py compiles")
    ok = True
    for marker, rel in markers:
        if v / rel not in installed:
            print(f"marker {marker!r} in {rel}: a wheel file, checked at build time")
            continue
        found = marker in (tree / v.relative_to("/") / rel).read_text()
        print(f"marker {marker!r} in {rel}: {'found' if found else 'MISSING'}")
        ok &= found
    built = [f"{h}  {p}" for p, h in sorted(installed.items())]
    measured = (r17 / "SHA256SUMS-main").read_text().splitlines()
    lib = "/flan_bounded_topk.so"
    cake = {f"{d}  {SITE}/flashinfer/experimental/cake_qsa_nvfp4/{p.split('/', 1)[1]}"
            for d, p in entries if p.startswith("cake-csrc/")}
    same = measured[:len(built)] == built
    print(f"SHA256SUMS-main: {len(built)} installed files {'equal' if same else 'DIFFER FROM'} the measured record")
    rest = [line for line in measured[len(built):] if not line.endswith(lib)]
    cake_ok = set(rest) == cake and len(rest) == 9
    print(f"SHA256SUMS-main: 9 Cake sources {'equal' if cake_ok else 'DIFFER FROM'} the measured record")
    lib_ok = len(measured) == len(built) + 10 and measured[-1].endswith(lib)
    print(f"SHA256SUMS-main: the compiled {lib[1:]} is the last entry: {'yes' if lib_ok else 'NO'}")
    srcs = r17 / "bounded-topk-src"
    print("sha256sum -c overlay/r17/bounded-topk-src/SOURCES.sha256")
    ok &= same and cake_ok and lib_ok and sha256_check("SOURCES.sha256", srcs)
    if not ok:
        return False
    # sparse-q: the image files its generator read, where r17 installs them; the rest are wheel files.
    pinned = [line.split() for line in (sq / "IMAGE.sha256").read_text().splitlines()]
    ours = {str(p.relative_to(SITE)): h for p, h in installed.items() if p.is_relative_to(SITE)}
    hits = [(h, p) for h, p in pinned if p in ours]
    for h, p in hits:
        print(f"IMAGE.sha256 {p}: {'OK' if ours[p] == h else 'DIFFERS from r17'}")
        ok &= ours[p] == h
    print(f"IMAGE.sha256: {len(hits)} of {len(pinned)} are r17 files; the other {len(pinned) - len(hits)} are wheel "
          "files, checked at build time")
    print("sha256sum -c overlay/r17-sparse-q/SHA256SUMS")
    ok &= sha256_check("SHA256SUMS", sq)
    site = tree / SITE.relative_to("/")
    listed = [line.split()[1] for line in (sq / "SHA256SUMS").read_text().splitlines()]
    for rel in listed:
        (site / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(sq / rel, site / rel)
        ast.parse((site / rel).read_text(), rel)
    print(f"sparse-q: {len(listed)} files installed, parse")
    for marker, rel in (("make_sparse_q_overlay.py", "vllm/v1/worker/gpu/spec_decode/flan_sparse_q.py"),
                        ('"sparse"', "vllm/config/speculative.py")):
        found = marker in (site / rel).read_text()
        print(f"grep -q {marker!r} {rel}: {'found' if found else 'MISSING'}")
        ok &= found
    return ok


def main():
    work = tempfile.mkdtemp(prefix="check-overlay-")
    tree, share = os.path.join(work, "vllm"), os.path.join(work, "share")
    os.makedirs(tree)
    os.makedirs(share)
    dockerfile = os.path.join(ROOT, "Dockerfile")
    ok, stage = True, None
    try:
        for ins in instructions(dockerfile):
            word, _, rest = ins.partition(" ")
            if word == "FROM":
                stage = rest.split(" AS ")[-1].strip()
                if stage.startswith("r17"):
                    break
                print(f"== stage {stage}")
            elif word == "COPY":
                src, dst = shlex.split(rest)
                if dst.startswith("${V}/"):
                    target = os.path.join(tree, dst[len("${V}/"):])
                elif dst.startswith(SHARE):
                    target = os.path.join(share, dst[len(SHARE):])
                else:
                    raise SystemExit(f"{stage}: unexpected COPY destination {dst}")
                if src.endswith("/"):
                    shutil.copytree(os.path.join(ROOT, src), target, dirs_exist_ok=True)
                    continue
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copyfile(os.path.join(ROOT, src), target)
            elif word == "RUN":
                var = {}
                for cmd in (c.strip() for c in rest.split("&&")):
                    ok &= run_step(cmd, tree, share, work, var)
                if not ok:
                    break
        if ok:
            ok = check_r17(open(dockerfile).read(), work)
    finally:
        shutil.rmtree(work)
    print("check-overlay: OK" if ok else "check-overlay: FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
