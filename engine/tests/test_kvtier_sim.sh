#!/bin/bash
# The KV store's CPU suite (k31_engine/kvtier.py): engine/tests/kvtier_sim.py's scenarios in the kimi-k31 image without
# a GPU (no network, cores 50-71, nice 19, no core dumps), the image's scheduler and connector with kvtier's changes and
# its audit installed. Three groups: one step at a time; two steps in flight (the engine's batch queue under async
# scheduling, loads landing before the previous step's forward); drafts with rejections (4 per step, DSpark-like); the
# automatic mode (a 1-block store is off: nothing stored or loaded; a store shrunk to 24 GiB works as any other).
#   engine/tests/test_kvtier_sim.sh [OUT_DIR] [SUITE]      SUITE: quick (no long soak) | full (default: adds a soak of
#                                                           10^6 steps) | a list of case names
# Output: OUT_DIR/<case>.out (default ./kvtier-sim), one line per case, "KVTIER SIM: ALL PASS" or the failed cases.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ENGINE=$(cd "$HERE/.." && pwd)
OUT=${1:-$PWD/kvtier-sim}
SUITE=${2:-full}
IMG=${IMG:-vllm/vllm-openai:kimi-k31}
JOBS=${JOBS:-6}
mkdir -p "$OUT"
SOAK11="soak --iters 600 --convs 30 --abort 0.0005 --seed 11 --host-gib 44"
SOAK12="soak --iters 600 --convs 30 --abort 0.0005 --reset 0.00005 --seed 12 --host-gib 44"
SOAK13="soak --iters 600 --convs 60 --abort 0.001 --seed 13 --host-gib 20"
CHURN="churn --host-gib 44 --prompt 120000 --fill-prompt 60000 --turns 40"
CASES=(
  "s-basic|basic"
  "s-salt|salt --host-gib 64"
  "s-edge|edge --host-gib 400 --min-store 0 --min-hit 0"
  "s-tail|tail"
  "s-tail-vllm|tail --no-tail-fix"
  "s-max|max"
  "s-full|full --host-gib 6 --iters 80"
  "s-churn|$CHURN --expect-return"
  "s-churn-lru|$CHURN --no-demote"
  "s-preempt|preempt --prompt 30000 --gen 20000"
  "s-preempt60|preempt --prompt 60000 --gen 6000"
  "s-share|share --prompt 45000 --fill 3"
  "s-soak11|$SOAK11"
  "s-soak12|$SOAK12 --async-sched --copy-delay 2"
  "s-soak13|$SOAK13 --async-sched --copy-delay 5"
  "f-basic|basic --inflight 2"
  "f-salt|salt --host-gib 64 --inflight 2"
  "f-edge|edge --host-gib 400 --min-store 0 --min-hit 0 --inflight 2"
  "f-tail|tail --inflight 2"
  "f-max|max --inflight 2 --copy-delay 2"
  "f-preempt|preempt --prompt 30000 --gen 20000 --inflight 2"
  "f-churn|$CHURN --expect-return --inflight 2"
  "f-soak11|$SOAK11 --inflight 2"
  "f-soak12|$SOAK12 --inflight 2 --copy-delay 2"
  "f-soak13|$SOAK13 --inflight 2 --copy-delay 5"
  "d-spec|spec --drafts 4 --fill 3"
  "d-basic|basic --drafts 4"
  "d-tail|tail --drafts 4"
  "d-max|max --drafts 4"
  "d-preempt|preempt --prompt 30000 --gen 20000 --drafts 4"
  "d-churn|$CHURN --expect-return --drafts 4"
  "d-soak11|$SOAK11 --drafts 4"
  "d-soak12|$SOAK12 --drafts 4 --copy-delay 2"
  "d-soak13|$SOAK13 --drafts 4 --copy-delay 5 --accept 0.4"
  "o-soak|$SOAK11 --auto --host-gib 0.6 --expect-off"
  "o-churn|$CHURN --auto --host-gib 0.6 --expect-off"
  "o-preempt|preempt --prompt 30000 --gen 20000 --auto --host-gib 0.6 --expect-off --inflight 2"
  "a-soak|$SOAK12 --auto --host-gib 24 --async-sched --copy-delay 2"
  "a-churn|$CHURN --auto --host-gib 24"
)
LONG=("s-soak1m|soak --iters 1000000 --max-steps 1000000 --convs 40 --abort 0.0005 --reset 0.00002 --seed 14 --host-gib 44")
case "$SUITE" in
  quick) ;;
  full) CASES+=("${LONG[@]}") ;;
  *) want=" $SUITE "; sel=(); for c in "${CASES[@]}" "${LONG[@]}"; do case "$want" in *" ${c%%|*} "*) sel+=("$c");; esac; done
     CASES=("${sel[@]}") ;;
esac
[ ${#CASES[@]} -gt 0 ] || { echo "KVTIER SIM: no case named in '$SUITE'"; exit 2; }
one() {
  local name=${1%%|*} args=${1#*|}
  # shellcheck disable=SC2086
  timeout -s KILL ${TMO:-3600} docker run --rm --name kvsim-$name-$$ --network none --cpuset-cpus 50-71 --ulimit core=0 \
    --memory 8g --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 -e CUDA_VISIBLE_DEVICES= -v "$ENGINE":/engine:ro --entrypoint nice "$IMG" \
    -n 19 python3 -I /engine/tests/kvtier_sim.py $args --audit < /dev/null > "$OUT/$name.out" 2>&1
  local rc=$?
  [ $rc -eq 137 ] && docker kill kvsim-$name-$$ > /dev/null 2>&1
  echo "$name rc=$rc $(grep -aE '^RESULT' "$OUT/$name.out" | tail -1)"
}
export -f one; export OUT IMG ENGINE
START=$(date +%s)
printf '%s\n' "${CASES[@]}" | xargs -P "$JOBS" -I{} bash -c 'one "$@"' _ {} | tee "$OUT/summary.txt"
FAILED=$(grep -v " rc=0 RESULT .*: PASS" "$OUT/summary.txt" | cut -d' ' -f1 | tr '\n' ' ')
echo "($(( $(date +%s) - START )) s, $(wc -l < "$OUT/summary.txt") cases)"
[ -z "$FAILED" ] && echo "KVTIER SIM: ALL PASS" || echo "KVTIER SIM: FAILED: $FAILED"
[ -z "$FAILED" ]
