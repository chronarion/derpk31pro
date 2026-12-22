#!/bin/bash
# derpk31pro: MegaMoE's trimmed build against the one served today, byte for byte, on one GB300 alone (~5 min [est]):
# tests/fork/mm_bytes.py, a process a build, in one fresh container of the kimi-k31 image. Builds, in this order:
#   served  overlay/megamoe_k31
#   trim    K31_MM_K2=1 K31_MM_K2D=1 K31_MM_LEAN=1: overlay/megamoe_k31_k2d with DRP_LEAN 15
#   trim    again, in a process of its own
#   k2, k2d (only if trim differs) K31_MM_K2=1 alone, and with K31_MM_K2D=1: which step brings the difference
# usage: run_mm_bytes.sh OUT      (PLAN=1: what it would run; ENVS="TS=1-8 BIG=": the test's settings; TIMEOUT=780 seconds)
# Output: OUT/mm_bytes.out, its "MMB" lines printed; the last one "MMB VERDICT PASS | FAIL: ...". Exit 0 PASS, 1 FAIL, 3 not
# started. GB300 only, --rm, no core dumps, cores ${CPUS:-48-55}, no network; needs ~20 GB of GPU memory.
set -u
[ $# -ge 1 ] || { echo "usage: run_mm_bytes.sh OUT"; exit 3; }
OUT=$1
ENGINE=$(cd "$(dirname "$0")/../.." && pwd)
IMG=${IMG:-vllm/vllm-openai:kimi-k31}
CNAME=${CNAME:-k31-mm-bytes}
CPUS=${CPUS:-48-55}
for f in tests/fork/mm_bytes.py tests/fork/k31_fork_common.py k31_engine/sf6rows.py \
         overlay/megamoe_k31/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_situ.cuh \
         overlay/megamoe_k31_k2/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_situ.cuh \
         overlay/megamoe_k31_k2d/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_situ.cuh; do
  [ -s "$ENGINE/$f" ] || { echo "run_mm_bytes: no $ENGINE/$f"; exit 3; }
done
grep -q '^#if DRP_LEAN & 4$' "$ENGINE/overlay/megamoe_k31_k2d/include/deep_gemm/scheduler/mega_moe.cuh" \
  || { echo "run_mm_bytes: the K2D headers have no DRP_LEAN"; exit 3; }
EARGS=""; for kv in ${ENVS:-}; do EARGS="$EARGS -e $kv"; done
# shellcheck disable=SC2016
IN='t=/engine/tests/fork/mm_bytes.py; o=/engine/overlay
ARM=served FORK=$o/megamoe_k31 DG_JIT_CACHE_DIR=/tmp/jit-served python3 $t; r=$?
[ $r = 0 ] || { echo "MMB VERDICT FAIL: the served build ended with $r"; exit 1; }
bad=0
for n in 1 2; do
  ARM=trim FORK=$o/megamoe_k31_k2d DEFINES=DRP_LEAN=15 DG_JIT_CACHE_DIR=/tmp/jit-trim python3 $t; r=$?
  [ $r = 0 ] || { bad=$r; break; }
done
if [ $bad = 2 ]; then
  ARM=k2 FORK=$o/megamoe_k31_k2 DG_JIT_CACHE_DIR=/tmp/jit-k2 python3 $t; a=$?
  ARM=k2d FORK=$o/megamoe_k31_k2d DG_JIT_CACHE_DIR=/tmp/jit-k2d python3 $t; b=$?
  echo "MMB VERDICT FAIL: the trimmed build gives other bytes or pick counts (K2 alone $([ $a = 0 ] && echo equal || echo "exit $a"), K2 and K2D $([ $b = 0 ] && echo equal || echo "exit $b"))"; exit 1
fi
[ $bad = 0 ] || { echo "MMB VERDICT FAIL: the trimmed build ended with $bad"; exit 1; }
echo "MMB VERDICT PASS: K2 + K2D + the lean start give the served bytes and pick counts in every call, in two processes"'
CMD=(docker run --rm --name "$CNAME" --network none --ulimit core=0 --cpuset-cpus "$CPUS" --memory 64g --user "$(id -u):$(id -g)"
  -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=4 -e TRITON_CACHE_DIR=/tmp/triton
  -e ENGINE=/engine $EARGS -v "$ENGINE:/engine:ro")
if [ "${PLAN:-0}" = 1 ]; then
  echo "engine $ENGINE; out $OUT/mm_bytes.out; up to ${TIMEOUT:-780} s"; echo "${CMD[*]} --device nvidia.com/gpu=<the GB300> $IMG"; echo "PLAN OK"; exit 0
fi
GB=${GB:-$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F", " 'index($2, "GB300") {print $1; exit}')}
[ -n "$GB" ] || { echo "run_mm_bytes: no GB300 here"; exit 3; }
mkdir -p "$OUT" || exit 3
trap 'docker rm -f "$CNAME" > /dev/null 2>&1' EXIT
START=$(date +%s)
timeout -s KILL "${TIMEOUT:-780}" "${CMD[@]}" --device "nvidia.com/gpu=$GB" --entrypoint bash "$IMG" -c "$IN" > "$OUT/mm_bytes.out" 2>&1 < /dev/null
RC=$?
echo "EXIT $RC after $(( $(date +%s) - START )) s" >> "$OUT/mm_bytes.out"
grep -aE "^MMB|Error|Traceback|^EXIT|stuck" "$OUT/mm_bytes.out" | cut -c1-330 | head -80
grep -aq "^MMB VERDICT PASS" "$OUT/mm_bytes.out" && [ $RC = 0 ] && exit 0
grep -aq "^MMB VERDICT" "$OUT/mm_bytes.out" || echo "MMB VERDICT FAIL: no verdict (exit $RC)"
exit 1
