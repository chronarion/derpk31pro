#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed and a fake /proc/meminfo (MEMINFO): the KV store setting
# (KV_HOST_GB). Off (unset or 0): the command line has none of the store's flags, the engine's memory limit is the
# profile's, and a host with more than 40 GiB to spare after the start gets one hint line. On: the offloading flags,
# VLLM_USE_SIMPLE_KV_OFFLOAD and K31_KV_HOST(_GB) reach the container, the memory limit grows by KV_HOST_GB, and the two
# command lines differ by nothing else. Refusals before anything starts, each with a plain message: not a whole number;
# a limit beyond the host's memory (naming the largest KV_HOST_GB that fits); no limit and no room. Nothing starts: the
# stubs log their arguments; k31.sh runs from a copy of the engine's k31.sh and profiles with its own config.env.
#   engine/tests/test_k31sh_kvhost.sh [WORKDIR]     (WORKDIR: an empty folder; default mktemp)
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/repo/tools/runner/universes" "$W/model" "$W/native" "$W/hi2" "$W/draft" "$W/means" "$W/state"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$W/repo/engine/"
printf 'export K31_MODE=staged\n' > "$W/repo/engine/profiles/nolimit.env"      # (a profile without a memory limit)
cat > "$W/repo/config.env" <<EOC
NATIVE=$W/native
MODEL=$W/model
HI2_DIR=$W/hi2
DRAFT=$W/draft
MEANS_DIR=$W/means
STATE=$W/state
KLD_DIR=$W/state/kl
PORT=8199
EOC
cat > "$W/bin/docker" <<'EOS'
#!/bin/bash
echo "docker $*" >> "$STUB_LOG"
case "$1" in run) echo fake-id;; inspect) if [ "${2:-}" = -f ]; then echo running; else exit 1; fi;; logs) echo "fake log";; esac
exit 0
EOS
cat > "$W/bin/curl" <<'EOS'
#!/bin/bash
case "$*" in *http_code*) printf 200 ;; *) echo '{"data":[]}' ;; esac
EOS
cat > "$W/bin/nvidia-smi" <<'EOS'
#!/bin/bash
echo "GPU-84b21d5a-e28c-3068-93f1-5ca038d90ded, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
echo "GPU-73779fc7-ce41-b87b-5239-16e36ce490fe, NVIDIA GB300"
EOS
chmod +x "$W/bin/"*
meminfo() { printf 'MemTotal:       %d kB\nMemFree:        1000 kB\nMemAvailable:   %d kB\n' $(($1 << 20)) $(($2 << 20)) > "$W/meminfo"; }
FAIL=0
run() { local case=$1 prof=$2; shift 2; export STUB_LOG=$W/$case.log; : > "$STUB_LOG"
  OUT=$(env -i HOME="$HOME" PATH="$W/bin:/usr/bin:/bin" STUB_LOG="$STUB_LOG" MEMINFO="$W/meminfo" "$@" bash "$W/repo/engine/k31.sh" up "$prof" 2>&1); RC=$?
  RUN=$(grep '^docker run ' "$STUB_LOG" | grep -v -- '-m band.sidecar' || true); echo "$OUT" > "$W/$case.out"; }
has() { case "$RUN" in *"$1"*) return 0;; esac; return 1; }
said() { case "$OUT" in *"$1"*) return 0;; esac; return 1; }
ok() { if "$@"; then :; else return 1; fi; }
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }

meminfo 494 100
run off default
OFF=$RUN
{ [ "$RC" = 0 ] && ! has kv-offloading && ! has VLLM_USE_SIMPLE_KV_OFFLOAD && ! has K31_KV_HOST && has "--memory 420g " \
  && said "this host could give a KV store in host memory 80 GiB (KV_HOST_GB=80"; } \
  && pass "default, KV_HOST_GB unset: no store flags, --memory 420g, the hint names 80 GiB (100 available - 20)" \
  || fail "off (rc $RC): $(echo "$OUT" | tail -2)"
meminfo 494 55
run off-small default
{ [ "$RC" = 0 ] && ! said "could give"; } && pass "35 GiB to spare: no hint" || fail "off-small: $(echo "$OUT" | tail -1)"
meminfo 494 100
run zero default KV_HOST_GB=0
{ [ "$RC" = 0 ] && [ "$RUN" = "$OFF" ]; } && pass "KV_HOST_GB=0: the same command line as unset" || fail "zero (rc $RC)"
meminfo 494 67
run on default KV_HOST_GB=44
{ [ "$RC" = 0 ] && has "--kv-offloading-size 44 --kv-offloading-backend native" && has "-e VLLM_USE_SIMPLE_KV_OFFLOAD=1" \
  && has "-e K31_KV_HOST " && has "-e K31_KV_HOST_GB " && has "--memory 464g " && said "420g + 44 GiB = 464g" \
  && ! said "could give"; } \
  && pass "default, KV_HOST_GB=44: offloading flags, VLLM_USE_SIMPLE_KV_OFFLOAD=1, K31_KV_HOST(_GB), --memory 464g" \
  || fail "on (rc $RC): $(echo "$OUT" | grep -v '^\[k31' | tail -2) $(echo "$OUT" | grep 'KV store' )"
a=$(echo "$OFF" | tr ' ' '\n' | grep -v '^$' | sort)
b=$(echo "$RUN" | sed 's/ --kv-offloading-size 44 --kv-offloading-backend native / /; s/ -e VLLM_USE_SIMPLE_KV_OFFLOAD=1 / /; s/ -e K31_KV_HOST / /; s/ -e K31_KV_HOST_GB / /; s/--memory 464g/--memory 420g/' | tr ' ' '\n' | grep -v '^$' | sort)
[ "$a" = "$b" ] && pass "  the two command lines differ only by those" || fail "on/off other differences: $(diff <(echo "$a") <(echo "$b") | head -6 | tr '\n' ' ')"
grep -q "^KV_HOST_GB=" "$W/repo/config.env" || echo "KV_HOST_GB=10" >> "$W/repo/config.env"
run cfg default
{ [ "$RC" = 0 ] && has "--kv-offloading-size 10 " && has "--memory 430g "; } && pass "KV_HOST_GB=10 in config.env: --memory 430g" || fail "cfg (rc $RC)"
run env-over-cfg default KV_HOST_GB=44
{ [ "$RC" = 0 ] && has "--kv-offloading-size 44 "; } && pass "the environment wins over config.env" || fail "env-over-cfg"
sed -i '/^KV_HOST_GB=/d' "$W/repo/config.env"
run nortx nortx KV_HOST_GB=20
{ [ "$RC" = 0 ] && has "--memory 480g " && has "--kv-offloading-size 20 "; } && pass "nortx (460g), KV_HOST_GB=20: --memory 480g" || fail "nortx (rc $RC): $(echo "$OUT" | tail -1)"
run big default KV_HOST_GB=80
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "KV_HOST_GB=80 does not fit" && said "more than this host's 494 GiB" && said "KV_HOST_GB=74 or less fits"; } \
  && pass "default, KV_HOST_GB=80 on a 494-GiB host: refused before anything starts, KV_HOST_GB=74 named" \
  || fail "big (rc $RC): $(echo "$OUT" | tail -1)"
run limit default KV_HOST_GB=44 MEM_LIMIT=500g
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "no room for a store beside it: KV_HOST_GB=0"; } \
  && pass "MEM_LIMIT=500g + 44: refused, no room beside it" || fail "limit (rc $RC): $(echo "$OUT" | tail -1)"
run limit2 default KV_HOST_GB=20 MEM_LIMIT=430000m
{ [ "$RC" = 0 ] && has "--memory 471520m" || has "--memory 494394245120 "; } && pass "MEM_LIMIT=430000m + 20 GiB (not whole GiB: bytes)" \
  || { [ "$RC" = 0 ] && echo "$RUN" | grep -oE -- "--memory [^ ]+" | grep -q "$(( (430000 << 20) + (20 << 30) ))" \
       && pass "MEM_LIMIT=430000m + 20 GiB: --memory in bytes" || fail "limit2 (rc $RC): $(echo "$RUN" | grep -oE -- '--memory [^ ]+')"; }
run word default KV_HOST_GB=lots
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "KV_HOST_GB=lots: give a whole number of GiB"; } && pass "KV_HOST_GB=lots: refused" || fail "word (rc $RC)"
run badlim default KV_HOST_GB=4 MEM_LIMIT=lots
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "MEM_LIMIT=lots: not a memory size"; } && pass "MEM_LIMIT=lots with the store: refused" || fail "badlim (rc $RC)"
run nolimit nolimit KV_HOST_GB=44
{ [ "$RC" = 0 ] && ! has "--memory" && has "--kv-offloading-size 44 " && said "no memory limit for the engine"; } \
  && pass "a profile without a limit: no --memory, the store on" || fail "nolimit (rc $RC): $(echo "$OUT" | tail -1)"
run nolimit-big nolimit KV_HOST_GB=480
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "does not fit in this host's 494 GiB with 20 GiB to spare"; } \
  && pass "no limit, KV_HOST_GB=480: refused" || fail "nolimit-big (rc $RC): $(echo "$OUT" | tail -1)"
run lead default KV_HOST_GB=044
{ [ "$RC" = 0 ] && has "--kv-offloading-size 44 " && has "--memory 464g "; } && pass "KV_HOST_GB=044 reads as 44" || fail "lead (rc $RC)"
[ $FAIL = 0 ] && echo "K31SH KV_HOST: ALL PASS" || echo "K31SH KV_HOST: FAIL"
exit $FAIL
