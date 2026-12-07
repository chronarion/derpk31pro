#!/bin/bash
# derpk31pro 1.6, K: designs C1 and C3 on the GB300 from the K build of the fork's headers (tests/fork/k_test.py): the
# K31X block against the kernel without it, in one fresh container of the kimi-k31 image (the K build laid over a copy
# of the include tree: FORK_VIA=copy; fresh JIT cache). usage: run_k.sh [TAG] ["ENV=VAL ..."]. Output: $OUT/TAG.out
# (default OUT=$PWD/out). --rm, no core dumps, cores 48-51, no network, at most TIMEOUT seconds (default 1500; killed on
# a hang).
set -u
TAG=${1:-k}; ENVS=${2:-}
HERE=$(cd "$(dirname "$0")" && pwd)
ENGINE=$(cd "$HERE/../.." && pwd)
OVERLAY=${OVERLAY:-$ENGINE/overlay/megamoe_k31_k}
OUT=${OUT:-$PWD/out}
IMG=${IMG:-vllm/vllm-openai:kimi-k31}
GB=${GB:-$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F", " 'index($2, "GB300") {print $1; exit}')}
mkdir -p "$OUT"
EARGS=""
for kv in $ENVS; do EARGS="$EARGS -e $kv"; done
START=$(date +%s)
timeout -s KILL ${TIMEOUT:-1500} docker run --rm --name ${NAME:-k31-$TAG} --device nvidia.com/gpu=$GB \
  --ulimit core=0 --cpuset-cpus 48-51 --cpus 4 --memory ${MEM:-48g} --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=4 -e FORK=/overlay -e MODE=fork -e FORK_VIA=copy \
  -e ENGINE=/engine $EARGS -v "$HERE":/tests:ro -v "$OVERLAY":/overlay:ro -v "$ENGINE":/engine:ro -v "$OUT":/out \
  --entrypoint python3 $IMG /tests/k_test.py < /dev/null > "$OUT/$TAG.out" 2>&1
RC=$?
[ $RC -eq 137 ] && docker kill ${NAME:-k31-$TAG} > /dev/null 2>&1
echo "EXIT $RC after $(( $(date +%s) - START )) s" >> "$OUT/$TAG.out"
echo "$TAG: exit $RC -> $OUT/$TAG.out"
grep -h "^PASS\|^FAIL\|^K time\|^K TEST\|Traceback\|Error\|^device" "$OUT/$TAG.out" | cut -c1-240
exit $RC
