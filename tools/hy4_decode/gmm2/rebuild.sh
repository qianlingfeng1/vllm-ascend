#!/bin/bash
# CPU rebuild only. Never replaces a verified object.
set -euo pipefail
test "$#" -eq 1
[[ "${ASCEND_RT_VISIBLE_DEVICES-unset}" == "" ]]
base=$(cd -- "$(dirname "$0")" && pwd)
out=$1
name=t64f
[[ $name =~ ^[a-z0-9]+$ ]]
mkdir "$out"
cd "$out"
cp "$base/$name.py" "$name.py"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MAX_JOBS=2 CMAKE_BUILD_PARALLEL_LEVEL=2
export CANNBOTDSL_NPU_ARCH=dav-3510 CANNBOTDSL_CACHE_DIR="$PWD/artifacts" PYTHONDONTWRITEBYTECODE=1
export CANNBOTDSL_DUMP_ASCENDC=1 CANNBOTDSL_DUMP_DIR="$PWD/dump"
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/xdg" TRITON_CACHE_DIR="$PWD/triton" TORCH_EXTENSIONS_DIR="$PWD/torch"
export ASCEND_WORK_PATH="$PWD/ascend" ASCEND_PROCESS_LOG_PATH="$PWD/logs"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$ASCEND_WORK_PATH" "$ASCEND_PROCESS_LOG_PATH"
grep -qx version=9.3.0.P253 /usr/local/Ascend/cann/aarch64-linux/ascend_toolkit_install.info
python3 -B - <<'PY'
import ast,hashlib,os,pathlib
assert os.nice(0)==19 and len(os.sched_getaffinity(0))<=2 and os.environ["ASCEND_RT_VISIBLE_DEVICES"]==""
src=pathlib.Path("/usr/local/Ascend/cann/python/site-packages/cann_ops_transformer/ops/attention/quant_mla_prolog/op_dsl/quant_mla_prolog.py").read_bytes()
assert hashlib.sha256(src).hexdigest()=="5525eddec97f2e030987d214d88626029203fbb1893abe688406067e77c3c5d8"
stop=next(n.end_lineno for n in ast.parse(src).body if isinstance(n,ast.ClassDef) and n.name=t64f
pathlib.Path("private_qa.py").write_bytes(b"".join(src.splitlines(True)[:stop]))
PY
python3 -B -u "$name.py"
sha256sum "$name.py" "$name.so" "$name.so.meta.json"
sha256sum -c - <<'HASHES'
d58ae4821274cfe1e36551586f32b29856b53a5a6f5f9300dd377b3db5051174  t64f.so
9ba551ed564d91ad11a3d8d35c947dc2e15bbdc77cd003df9b5b92ad7ace3b75  t64f.so.meta.json
HASHES
