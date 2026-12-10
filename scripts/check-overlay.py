#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Repeat docker/Dockerfile's build-time overlay checks without Docker or the base image.

    python3 scripts/check-overlay.py

For each stage in order, the stage's `COPY overlay/...` sources go to their paths under a scratch copy of the image's
vllm package directory (a later stage overwrites an earlier file, as in the image; a directory COPY lands under
/usr/local/share/flan-qwen4/ and its RUN line installs the files its SHA256SUMS lists); then the checks of the stage's
RUN line run on them: `sha256sum -c` on the stage's SHA256SUMS from inside that directory, an inline
`echo "<sha256>  <file>" | sha256sum -c` on a file the stage copies outside the package, `ast.parse` on the listed
files and every `grep -q` marker. The last check of each RUN line, `import vllm`, needs the base image and is not
repeated.
Exits 1 at the first failing stage. Stdlib only, plus sha256sum (or shasum -a 256) and grep.
"""
import ast
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docker")
SHARE = "/usr/local/share/flan-qwen4/"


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


def sha256_check(sums, cwd):
    tool = ["sha256sum", "-c"] if shutil.which("sha256sum") else ["shasum", "-a", "256", "-c"]
    r = subprocess.run(tool + [sums], cwd=cwd, capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    return r.returncode == 0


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


def main():
    work = tempfile.mkdtemp(prefix="check-overlay-")
    tree, share = os.path.join(work, "vllm"), os.path.join(work, "share")
    os.makedirs(tree)
    os.makedirs(share)
    ok, stage = True, None
    try:
        for ins in instructions(os.path.join(ROOT, "Dockerfile")):
            word, _, rest = ins.partition(" ")
            if word == "FROM":
                stage = rest.split(" AS ")[-1].strip()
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
    finally:
        shutil.rmtree(work)
    print("check-overlay: OK" if ok else "check-overlay: FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
