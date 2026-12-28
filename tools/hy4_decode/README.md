# HY4 Flash decode on Ascend 950DT

Use a fresh writable checkout, installed in editable mode. These optional kernels target the 28-Cube, 56-Vector 9572, CANN 9.3.0.P253, the matching CANNBotDSL, torch_npu, Triton and FlashInfer nightly with source. Set NIGHTLY to the original flashinfer package directory and PRIVATE to a fresh absolute output path. Run from the repository root in a dedicated Linux shell. Keep the exported environment for all workers. Use a trusted build directory. Build scripts validate version-specific source or artifact identities. A mismatch requires revalidation.

Use static residual packing only with immutable weights. Restart, rebuild packed weights and capture graphs again after a weight change. The PKI pair requires both matching metadata and index operators. Its selection can change generated tokens relative to Lightning Indexer. Keep the original FlashInfer installation intact. To disable these external artifacts, start new workers in a clean environment.

```bash
set -eo pipefail
: "${NIGHTLY:?}" "${PRIVATE:?}"
mkdir -p "$PRIVATE"
KIT="$PRIVATE/kernels"
mkdir "$KIT"
cp -R tools/hy4_decode/* "$KIT/"
# Restore the measured source bytes used by the pinned build manifests.
for src in df28/layout.py df28/up28.py dfa28/attn28.py sfp28/layout.py; do
    printf "\n" >> "$KIT/$src"
done
export CANNBOTDSL_NPU_ARCH=dav-3510
model=vllm_ascend/models/hy_v4_flash
ASCEND_RT_VISIBLE_DEVICES='' python3 -B "$model/_decode_ihc/hyper_toolchain.py"
ASCEND_RT_VISIBLE_DEVICES='' python3 -B "$model/_decode_ihc/hyper_toolchain.py" --verify-only
export HY4_ROUTE_PAIR_DIR="$PRIVATE/route-bin"
ASCEND_RT_VISIBLE_DEVICES='' python3 -B "$model/_decode_route_pair/build.py"
ASCEND_RT_VISIBLE_DEVICES='' python3 -B "$KIT/pki/build.py" "$NIGHTLY" "$PRIVATE/fi28" --jobs 4
source "$PRIVATE/fi28/activate.sh"
ASCEND_RT_VISIBLE_DEVICES='' python3 -B "$model/_decode_value28/build.py"
ASCEND_RT_VISIBLE_DEVICES='' python3 -B "$model/_decode_value28/build.py" --check
cpus=$(python3 -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:2])))')
(cd "$KIT/qml28" && ASCEND_RT_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MAX_JOBS=2 nice -n 12 taskset -c "$cpus" python3 -B build.py pipe)
export HY4_QML28_DIR="$KIT/qml28/bin/pipe"
(cd "$KIT/swagate28" && ASCEND_RT_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MAX_JOBS=2 nice -n 12 python3 -B build.py g26)
export HY4_SWAGATE28=g26 HY4_SWAGATE28_DIR="$KIT/swagate28/a5_g26"
export HY4_RESIDUALNZ_STATIC=1 HY4_RESIDUAL24_DIR="$PRIVATE/latent66"
ASCEND_RT_VISIBLE_DEVICES='' python3 -B "$model/_decode_residual24/build.py"
(cd "$KIT/sfp28" && ASCEND_RT_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MAX_JOBS=2 nice -n 12 python3 -B build.py t28)
test -s "$KIT/sfp28/a5_t28/stamp.json"
export HY4_SF_INPUT28=t28 HY4_SF_INPUT28_DIR="$KIT/sfp28"
(cd "$KIT/dfa28" && ASCEND_RT_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MAX_JOBS=2 nice -n 12 python3 -B build.py c32)
export HY4_DFA28=c32 HY4_DFA28_DIR="$KIT/dfa28/a5_c32"
(cd "$KIT/df28" && ASCEND_RT_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MAX_JOBS=2 nice -n 12 python3 -B build.py s96)
export HY4_DF28=s96 HY4_DF28_DIR="$KIT/df28/a5_s96"
ASCEND_RT_VISIBLE_DEVICES='' nice -n 19 taskset -c "$cpus" bash "$KIT/gmm2/rebuild.sh" "$PRIVATE/gmm2"
export HY4_GMM2_DIR="$PRIVATE/gmm2"
export HY4_HEAD28=both
```
