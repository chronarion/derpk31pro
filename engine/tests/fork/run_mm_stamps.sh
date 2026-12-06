#!/bin/bash
# derpk31pro: where MegaMoE's fixed cost goes (tests/fork/mm_stamps.py): the overlay's kernel with timestamps inside
# (VARIANT=stamps on a copy of the include tree, never deployed), in one fresh container of the kimi-k31 image on the
# GB300 (fresh JIT cache: the instrumented kernel is compiled for this run only). usage: run_mm_stamps.sh [TAG]
# ["ENV=VAL ..."]. Output: $OUT/TAG.out (default OUT=$PWD/out). --rm, no core dumps, cores 48-51, no network, at most
# TIMEOUT seconds (default 900; killed on a hang). ~7 GB of GPU memory (E = 256 experts + a 256 MB L2 flush buffer).
set -u
TAG=${1:-mmstamps}; ENVS=${2:-}
HERE=$(cd "$(dirname "$0")" && pwd)
ENGINE=$(cd "$HERE/../.." && pwd)
OVERLAY=${OVERLAY:-$ENGINE/overlay/megamoe_k31}
OUT=${OUT:-$PWD/out}
IMG=${IMG:-vllm/vllm-openai:kimi-k31}
GB=${GB:-$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F", " 'index($2, "GB300") {print $1; exit}')}
mkdir -p "$OUT"
EARGS=""
for kv in $ENVS; do EARGS="$EARGS -e $kv"; done
START=$(date +%s)
timeout ${TIMEOUT:-900} docker run --rm --name k31-$TAG --device nvidia.com/gpu=$GB \
  --ulimit core=0 --cpuset-cpus 48-51 --cpus 4 --memory ${MEM:-48g} --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e PYTHONUNBUFFERED=1 -e OMP_NUM_THREADS=4 -e FORK=/overlay -e MODE=fork -e FORK_VIA=copy -e VARIANT=stamps $EARGS \
  -v "$HERE":/tests:ro -v "$OVERLAY":/overlay:ro -v "$OUT":/out \
  --entrypoint python3 $IMG /tests/mm_stamps.py > "$OUT/$TAG.out" 2>&1
RC=$?
if [ $RC -eq 124 ] || [ $RC -eq 137 ]; then docker kill k31-$TAG >/dev/null 2>&1; fi
echo "EXIT $RC after $(( $(date +%s) - START )) s" >> "$OUT/$TAG.out"
echo "$TAG: exit $RC -> $OUT/$TAG.out"
grep -h "^T=\|^fit\|^done\|^globaltimer\|Traceback\|Error\|^device" "$OUT/$TAG.out" | cut -c1-260
exit $RC
