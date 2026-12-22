#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed and a fake /proc/meminfo (MEMINFO): the KV store setting
# (KV_HOST_GB). Unset: automatic, up to 44 GiB (K31_KV_HOST_AUTO_GB) and never past the host's memory with the
# engine's limit: the offloading flags, VLLM_USE_SIMPLE_KV_OFFLOAD, K31_KV_HOST(_GB, _AUTO) reach the container and the
# limit grows by the offered size; a host without 20 GiB beyond the limit gets the store off with one plain line and
# no flag. KV_HOST_GB=0 or empty: off, none of the store's flags, the profile's limit; the on and off command lines
# differ by nothing else. KV_HOST_GB=N: exactly N, refused before anything starts when the limit would pass the
# host's memory (naming the largest N that fits), with no limit and no room, or when N is not a whole number. After
# the start k31.sh repeats the engine's line about the store. Nothing starts: the stubs log their arguments; k31.sh
# runs from a copy of the engine's k31.sh and profiles with its own config.env.
#   engine/tests/test_k31sh_kvhost.sh [WORKDIR]     (WORKDIR: an empty folder; default mktemp)
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/repo/tools/runner/universes" "$W/model" "$W/native" "$W/hi2" "$W/draft" "$W/means" "$W/state"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$SRC/engine/overlay" "$W/repo/engine/"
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
KDA_RECOVER=0
EOC
cat > "$W/bin/docker" <<'EOS'
#!/bin/bash
echo "docker $*" >> "$STUB_LOG"
case "$1" in run) echo fake-id;; inspect) if [ "${2:-}" = -f ]; then echo running; else exit 1; fi;;
  logs) echo "K31_KV_HOST KV store in host memory: 76 blocks x 614,135,808 bytes = 43.47 GiB (sized automatically)";; esac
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
run auto default
AUTO=$RUN
{ [ "$RC" = 0 ] && has "--kv-offloading-size 44 --kv-offloading-backend native" && has "-e VLLM_USE_SIMPLE_KV_OFFLOAD=1" \
  && has "-e K31_KV_HOST " && has "-e K31_KV_HOST_GB " && has "-e K31_KV_HOST_AUTO " && has "--memory 464g " \
  && said "automatic, up to 44 GiB" && said "KV store in host memory: 76 blocks x 614,135,808 bytes = 43.47 GiB (sized automatically)"; } \
  && pass "default, KV_HOST_GB unset on a 494-GiB host: automatic up to 44 GiB, --memory 464g, the engine's line repeated" \
  || fail "auto (rc $RC): $(echo "$OUT" | grep 'KV store' | tr '\n' ' ')"
run off default KV_HOST_GB=0
OFF=$RUN
{ [ "$RC" = 0 ] && ! has kv-offloading && ! has VLLM_USE_SIMPLE_KV_OFFLOAD && ! has K31_KV_HOST && has "--memory 420g " \
  && said "KV store in host memory: off (KV_HOST_GB=0)"; } \
  && pass "KV_HOST_GB=0: none of the store's flags, --memory 420g, one line" || fail "off (rc $RC): $(echo "$OUT" | tail -2)"
run empty default KV_HOST_GB=
{ [ "$RC" = 0 ] && [ "$RUN" = "$OFF" ]; } && pass "KV_HOST_GB= (empty): the same command line as 0" || fail "empty (rc $RC)"
a=$(echo "$OFF" | tr ' ' '\n' | grep -v '^$' | sort)
b=$(echo "$AUTO" | sed 's/ --kv-offloading-size 44 --kv-offloading-backend native / /; s/ -e VLLM_USE_SIMPLE_KV_OFFLOAD=1 / /; s/ -e K31_KV_HOST / /; s/ -e K31_KV_HOST_GB / /; s/ -e K31_KV_HOST_AUTO / /; s/--memory 464g/--memory 420g/' | tr ' ' '\n' | grep -v '^$' | sort)
[ "$a" = "$b" ] && pass "  auto and off command lines differ only by the store's flags and the limit" || fail "auto/off other differences: $(diff <(echo "$a") <(echo "$b") | head -6 | tr '\n' ' ')"
meminfo 450 60
run smaller default
{ [ "$RC" = 0 ] && has "--kv-offloading-size 30 " && has "--memory 450g "; } \
  && pass "a 450-GiB host: automatic up to 30 GiB (what fits beside the 420g limit), --memory 450g" || fail "smaller (rc $RC): $(echo "$OUT" | grep 'KV store')"
meminfo 430 40
run tiny default
{ [ "$RC" = 0 ] && ! has kv-offloading && ! has K31_KV_HOST && has "--memory 420g " && said "KV store in host memory: off. The engine's memory limit (MEM_LIMIT 420g) leaves 10 GiB"; } \
  && pass "a 430-GiB host: off before anything starts (10 GiB beside the limit, under 20), one plain line" || fail "tiny (rc $RC): $(echo "$OUT" | grep 'KV store')"
meminfo 494 100
run nortx nortx
{ [ "$RC" = 0 ] && has "--kv-offloading-size 34 " && has "--memory 494g "; } && pass "nortx (460g): automatic up to 34 GiB, --memory 494g (the host's memory)" || fail "nortx (rc $RC): $(echo "$OUT" | grep 'KV store')"
run fnortx fast-nortx
{ [ "$RC" = 0 ] && has "--kv-offloading-size 34 " && has "--memory 494g "; } && pass "fast-nortx: the same" || fail "fast-nortx (rc $RC)"
run fast fast
{ [ "$RC" = 0 ] && has "--kv-offloading-size 44 " && has "--memory 464g "; } && pass "fast: automatic up to 44 GiB" || fail "fast (rc $RC)"
run nolimit nolimit
{ [ "$RC" = 0 ] && ! has "--memory" && has "--kv-offloading-size 44 " && has "-e K31_KV_HOST_AUTO "; } && pass "a profile without a limit: automatic up to 44, no --memory" || fail "nolimit (rc $RC)"
run autocap default K31_KV_HOST_AUTO_GB=30
{ [ "$RC" = 0 ] && has "--kv-offloading-size 30 " && has "--memory 450g "; } && pass "K31_KV_HOST_AUTO_GB=30: up to 30" || fail "autocap (rc $RC)"
run expl default KV_HOST_GB=10
{ [ "$RC" = 0 ] && has "--kv-offloading-size 10 " && has "--memory 430g " && ! has K31_KV_HOST_AUTO; } && pass "KV_HOST_GB=10: exactly 10, --memory 430g, not automatic" || fail "explicit (rc $RC)"
echo "KV_HOST_GB=12" >> "$W/repo/config.env"
run cfg default
{ [ "$RC" = 0 ] && has "--kv-offloading-size 12 " && has "--memory 432g "; } && pass "KV_HOST_GB=12 in config.env: --memory 432g" || fail "cfg (rc $RC)"
run env-over-cfg default KV_HOST_GB=44
{ [ "$RC" = 0 ] && has "--kv-offloading-size 44 " && ! has K31_KV_HOST_AUTO; } && pass "the environment wins over config.env" || fail "env-over-cfg"
sed -i '/^KV_HOST_GB=/d' "$W/repo/config.env"
run big default KV_HOST_GB=80
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "KV_HOST_GB=80 does not fit" && said "more than this host's 494 GiB" && said "KV_HOST_GB=74 or less fits"; } \
  && pass "KV_HOST_GB=80 on a 494-GiB host: refused before anything starts, KV_HOST_GB=74 named" || fail "big (rc $RC): $(echo "$OUT" | tail -1)"
run limit default KV_HOST_GB=44 MEM_LIMIT=500g
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "no room for a store beside it: KV_HOST_GB=0"; } && pass "MEM_LIMIT=500g + 44: refused" || fail "limit (rc $RC)"
run limit-auto default MEM_LIMIT=500g
{ [ "$RC" = 0 ] && ! has kv-offloading && has "--memory 500g " && said "KV store in host memory: off."; } && pass "MEM_LIMIT=500g, automatic: off, no refusal" || fail "limit-auto (rc $RC): $(echo "$OUT" | grep 'KV store')"
run word default KV_HOST_GB=lots
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "KV_HOST_GB=lots: give a whole number of GiB"; } && pass "KV_HOST_GB=lots: refused" || fail "word (rc $RC)"
run badlim default MEM_LIMIT=lots
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "MEM_LIMIT=lots: not a memory size"; } && pass "MEM_LIMIT=lots: refused" || fail "badlim (rc $RC)"
run nolimit-big nolimit KV_HOST_GB=480
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "does not fit in this host's 494 GiB with 20 GiB to spare"; } && pass "no limit, KV_HOST_GB=480: refused" || fail "nolimit-big (rc $RC)"
run lead default KV_HOST_GB=044
{ [ "$RC" = 0 ] && has "--kv-offloading-size 44 " && has "--memory 464g "; } && pass "KV_HOST_GB=044 reads as 44" || fail "lead (rc $RC)"
[ $FAIL = 0 ] && echo "K31SH KV_HOST: ALL PASS" || echo "K31SH KV_HOST: FAIL"
exit $FAIL
