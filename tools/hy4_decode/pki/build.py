"""Build the matched PKI kernel pair in a separate Ascend950 FlashInfer tree.

Pass the original flashinfer package directory and a destination that does not
exist. Source files, ABI and package identities are checked before publication.
No changes to site-packages, running workers or globally loaded CANN operators.
"""

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from argparse import ArgumentParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIR = ("pool_key_indexer", "pool_key_indexer_metadata")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root, expected, phase):
    for rel, pair in expected.items():
        path = (root / rel).resolve()
        if not path.is_relative_to(root) or digest(path) != pair[phase]:
            raise ValueError(f"Unexpected source bytes for {rel}")


def packages(root, expected):
    result = []
    for op in PAIR:
        name = "flashinfer_" + op
        matches = list((root / "data/op_packages").glob(f"*/packages/vendors/{name}"))
        if len(matches) != 1 or (expected and matches[0].parents[2].name != expected[name]):
            raise ValueError(f"Expected one matching package for {name}, found {matches}")
        if not (matches[0] / "op_api/lib/libcust_opapi.so").is_file():
            raise FileNotFoundError(name)
        result.append(matches[0].parents[2])
    if len(set(result)) != 2:
        raise RuntimeError("Each member of this ABI pair needs its own package")
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="flashinfer directory from the A5 wheel")
    parser.add_argument("destination", type=Path, help="new isolated directory")
    parser.add_argument("--jobs", type=int, default=2)
    opt = parser.parse_args()
    src = opt.source.resolve(strict=True)
    dst = opt.destination.resolve()
    if opt.jobs < 1 or dst.is_relative_to(src) or dst.exists():
        parser.error("Need a new sibling or independent path and a positive job count")
    manifest = json.loads((HERE / "indexer.json").read_bytes())
    verify(src / "data/build", manifest["files"], 0)
    packages(src, manifest["old"])
    if not shutil.which("git"):
        raise FileNotFoundError("git")
    dst.mkdir(parents=True)
    runtime = dst / "flashinfer"
    shutil.copytree(src, runtime, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    off = dst / "original-packages"
    off.mkdir()
    for package in packages(runtime, manifest["old"]):
        package.rename(off / package.name)
    shutil.copytree(runtime / "data/build/csrc", dst / "csrc")
    # Avoid git apply ignoring files outside a parent Git repository's cwd.
    patch = ["git", "-C", str(dst), "apply", "--no-index", "--whitespace=error"]
    subprocess.run([*patch, "--check", str(HERE / "indexer.patch")], check=True)
    subprocess.run([*patch, str(HERE / "indexer.patch")], check=True)
    verify(dst, manifest["files"], 1)
    for rel in manifest["files"]:
        shutil.copy2(dst / rel, runtime / "data/build" / rel)
    verify(runtime / "data/build", manifest["files"], 1)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(dst), env.get("PYTHONPATH")]))
    env["FLASHINFER_NPU_CACHE_DIR"] = str(dst / "cache")
    env["FLASHINFER_NPU_BUILD_JOBS"] = str(opt.jobs)
    args = [sys.executable, "-m", "flashinfer.aot", "--source-root", str(dst)]
    for op in PAIR:
        args.extend(["--kernel-id", f"ascendc/hy_v4/{op}/native/Ascend950"])
    subprocess.run([*args, "--freeze"], env=env, cwd=dst, check=True)
    subprocess.run(
        [
            *args,
            "--jobs",
            str(opt.jobs),
            "--output-dir",
            str(runtime / "data/op_packages"),
            "--cache-dir",
            str(dst / "cache"),
        ],
        env=env,
        cwd=dst,
        check=True,
    )
    built = packages(runtime, manifest.get("new"))
    ids = dict(zip(("flashinfer_" + o for o in PAIR), (p.name for p in built)))
    assert all(ids[k] != manifest["old"][k] for k in ids)
    (dst / "new.json").write_text(json.dumps(ids, indent=2) + "\n")
    verified = {path.name: digest(next(path.glob("packages/vendors/*/op_api/lib/libcust_opapi.so"))) for path in built}
    (dst / "verified.json").write_text(json.dumps(verified, indent=2) + "\n")
    (runtime / "_hy4_pki28.py").write_text("PA_Q6_CORE_GROUPS = 28\nPACKAGE_IDS = " + repr(ids) + "\n")
    activate = dst / "activate.sh"
    activate.write_text(
        "export PYTHONPATH=" + shlex.quote(str(dst)) + '"${PYTHONPATH:+:$PYTHONPATH}"\n'
        f"export FLASHINFER_NPU_CACHE_DIR={shlex.quote(str(dst / 'cache'))}\n"
    )
    print("Verified both PKI packages. Source in a fresh shell before starting new workers:")
    print("source", shlex.quote(str(activate)))


if __name__ == "__main__":
    main()
