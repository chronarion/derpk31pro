#!/bin/bash
# One GPU unit test or bench of engine/tests in a fresh container of the kimi-k31 image on the GB300 alone.
# usage: run_unit.sh TAG SCRIPT [ENV=VAL ...]   (SCRIPT relative to engine/tests, e.g. test_qsend.py)
# Mounts: engine at /engine (read-only), ../build/t15 at /work/t15 (read-only; test-only builds), $OUT at /out.
# Output: $OUT/TAG.out (default OUT=$PWD/out). --rm, no core dumps, cores 50-53, no network, uid of the caller, at
# most TIMEOUT seconds (default 900; the container is killed on a hang). NAME = the container's name (default k31-TAG).
set -u
TAG=$1; SCRIPT=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
ENGINE=$(cd "$HERE/.." && pwd)
REPO=$(cd "$ENGINE/.." && pwd)
OUT=${OUT:-$PWD/out}
IMG=${IMG:-vllm/vllm-openai:kimi-k31}
GB=${GB:-$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F", " 'index($2, "GB300") {print $1; exit}')}
mkdir -p "$OUT" "$REPO/build/t15"
EARGS=()
for kv in "$@"; do EARGS+=(-e "$kv"); done
START=$(date +%s)
timeout -s KILL ${TIMEOUT:-900} docker run --rm --name ${NAME:-k31-$TAG} --device nvidia.com/gpu=$GB --ulimit core=0 \
  --cpuset-cpus 50-53 --cpus 4 --memory 32g --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONUNBUFFERED=1 \
  -e PYTHONDONTWRITEBYTECODE=1 -e OUT=/out/$TAG.json "${EARGS[@]}" -v "$ENGINE":/engine:ro -v "$REPO/build/t15":/work/t15:ro \
  -v "$OUT":/out -w /engine --entrypoint python3 $IMG /engine/tests/$SCRIPT < /dev/null > "$OUT/$TAG.out" 2>&1
RC=$?
[ $RC -eq 137 ] && docker kill ${NAME:-k31-$TAG} > /dev/null 2>&1
echo "EXIT $RC after $(( $(date +%s) - START )) s" >> "$OUT/$TAG.out"
echo "$TAG: exit $RC -> $OUT/$TAG.out"
exit $RC
