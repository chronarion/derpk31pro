#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: K31_PROMPT_FOLD (k31_engine/fold.py), since 1.13 on in the
# profiles with the RTX (fast.env) and off in those without it (fast-nortx.env). 0: nothing reaches the engine and the
# command line is as 1.12's; 1: the engine gets K31_PROMPT_FOLD=1 and one line says so, the command line otherwise the
# same; the environment wins over the profile in every profile, config.env's value is kept by the RTX profiles; with
# CONTEXT=1M a profile's 1 is turned off with a plain line and an environment's 1 is refused before anything starts;
# any other value is refused. Nothing starts: the stubs log their arguments.
#   engine/tests/test_k31sh_fold.sh [WORKDIR]     (WORKDIR: an empty folder; default mktemp)
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/model" "$W/native" "$W/hi2" "$W/draft" "$W/means" "$W/state"
# (a hi2-k2 record store's layout.json and 92 layers of sparse files of their real sizes: k31.sh's store check)
printf '{"format": "hi2-k2", "experts": 896, "record_bytes": 8527872, "lo2_record_bytes": 9289728, "codes_bytes": 8257536}\n' > "$W/hi2/layout.json"
for L in $(seq -w 1 92); do truncate -s $((896 * 8527872)) "$W/hi2/L$L.hi2"; truncate -s $((896 * 9289728)) "$W/hi2/L$L.lo2"; done
printf '{\n "media_proc_cfg": {"in_patch_limit": 65536, "patch_size": 14, "merge_kernel_size": 2}\n}\n' > "$W/model/preprocessor_config.json"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$SRC/engine/overlay" "$W/repo/engine/"
mkdir -p "$W/repo/engine/k31_engine"; cp "$SRC/engine/k31_engine/storefiles.py" "$W/repo/engine/k31_engine/"
cat > "$W/repo/config.env" <<EOC
NATIVE=$W/native
MODEL=$W/model
HI2_DIR=$W/hi2
K31_EXACT_SRC=store
DRAFT=$W/draft
MEANS_DIR=$W/means
STATE=$W/state
KLD_DIR=$W/state/kl
PORT=8199
KDA_RECOVER=0
K31_INPROJ_DIR=0
EOC
cat > "$W/bin/docker" <<'EOS'
#!/bin/bash
echo "docker $*" >> "$STUB_LOG"
if [ "$1" = run ]; then
  case "$*" in *band.sidecar*) k=band;; *) k=engine;; esac
  echo "env $k FOLD=${K31_PROMPT_FOLD-unset}" >> "$STUB_LOG"
fi
case "$1" in run) echo fake-id;; inspect) if [ "${2:-}" = -f ]; then echo running; else exit 1; fi;; esac
exit 0
EOS
printf '#!/bin/bash\ncase "$*" in *http_code*) printf 200 ;; *) echo "{}" ;; esac\n' > "$W/bin/curl"
cat > "$W/bin/nvidia-smi" <<'EOS'
#!/bin/bash
echo "GPU-00000000-0000-0000-0000-000000000060, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
echo "GPU-00000000-0000-0000-0000-0000000000b3, NVIDIA GB300"
EOS
chmod +x "$W/bin/"*
printf 'MemTotal:       %d kB\nMemFree:        1000 kB\nMemAvailable:   %d kB\n' $((494 << 20)) $((480 << 20)) > "$W/meminfo"
FAIL=0
run() { local case=$1 prof=$2; shift 2; export STUB_LOG=$W/$case.log; : > "$STUB_LOG"
  OUT=$(env -i HOME="$HOME" PATH="$W/bin:/usr/bin:/bin" STUB_LOG="$STUB_LOG" MEMINFO="$W/meminfo" "$@" bash "$W/repo/engine/k31.sh" up $prof 2>&1); RC=$?
  RUN=$(grep '^docker run ' "$STUB_LOG" | grep -v -- '-m band.sidecar' || true); echo "$OUT" > "$W/$case.out"
  ENG=$(grep '^env engine ' "$STUB_LOG" | tail -1); }
has() { case "$RUN" in *"$1"*) return 0;; esac; return 1; }
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }
said() { case "$OUT" in *"$1"*) return 0;; esac; return 1; }
strip() { echo "$1" | sed 's# -e K31_PROMPT_FOLD # #' | tr ' ' '\n' | grep -v '^$' | sort; }
run zero default K31_PROMPT_FOLD=0
BASE=$RUN
{ [ "$RC" = 0 ] && [ -n "$RUN" ] && ! has "K31_PROMPT_FOLD" && [ "$ENG" = "env engine FOLD=unset" ] && ! said "K31_PROMPT_FOLD"; } \
  && pass "K31_PROMPT_FOLD=0: nothing reaches the engine, no line" || fail "zero (rc $RC): $ENG"
for p in default fast quality quality8; do                # (the profiles with the RTX: fast.env sets it)
  run def-$p $p
  { [ "$RC" = 0 ] && has "-e K31_PROMPT_FOLD " && [ "$ENG" = "env engine FOLD=1" ] \
    && said "K31_PROMPT_FOLD=1: a prompt's last 1-64 tokens are read with its last chunk"; } \
    && pass "$p, nothing set: on (the profile), the engine gets it, one line" || fail "$p default (rc $RC): $ENG $(echo "$OUT" | tail -1)"
  [ $p = default ] && { [ "$(strip "$RUN")" = "$(strip "$BASE")" ] && pass "  the command line otherwise as with 0" \
    || fail "on/off other differences: $(diff <(strip "$BASE") <(strip "$RUN") | head -6 | tr '\n' ' ')"; }
done
for p in nortx fast-nortx; do                              # (without the RTX: fast-nortx.env unsets it)
  run def-$p $p
  { [ "$RC" = 0 ] && ! has "K31_PROMPT_FOLD" && [ "$ENG" = "env engine FOLD=unset" ] && ! said "K31_PROMPT_FOLD"; } \
    && pass "$p, nothing set: off (the profile), nothing reaches the engine" || fail "$p default (rc $RC): $ENG"
done
for p in default fast nortx fast-nortx; do
  run on-$p $p K31_PROMPT_FOLD=1
  { [ "$RC" = 0 ] && has "-e K31_PROMPT_FOLD " && [ "$ENG" = "env engine FOLD=1" ]; } \
    && pass "$p, K31_PROMPT_FOLD=1 in the environment: on" || fail "$p on (rc $RC): $ENG $(echo "$OUT" | tail -1)"
  run off-$p $p K31_PROMPT_FOLD=0
  { [ "$RC" = 0 ] && [ "$ENG" = "env engine FOLD=unset" ]; } \
    && pass "$p, K31_PROMPT_FOLD=0 in the environment: off" || fail "$p off (rc $RC): $ENG"
done
echo "K31_PROMPT_FOLD=0" >> "$W/repo/config.env"
run cfg0 default
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine FOLD=unset" ]; } && pass "K31_PROMPT_FOLD=0 in config.env: kept by the profile (off)" \
  || fail "cfg0 (rc $RC): $ENG"
run envwins default K31_PROMPT_FOLD=1
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine FOLD=1" ]; } && pass "config.env's 0, K31_PROMPT_FOLD=1 in the environment: on" \
  || fail "envwins (rc $RC): $ENG"
sed -i '/^K31_PROMPT_FOLD=/d' "$W/repo/config.env"
run ctx default CONTEXT=1M
{ [ "$RC" = 0 ] && [ -n "$RUN" ] && [ "$ENG" = "env engine FOLD=unset" ] && said "K31_PROMPT_FOLD: off with CONTEXT=1M"; } \
  && pass "CONTEXT=1M, the profile's 1: off with a plain line, the start goes on" || fail "ctx (rc $RC): $ENG $(echo "$OUT" | tail -1)"
echo "K31_PROMPT_FOLD=1" >> "$W/repo/config.env"
run ctxcfg default CONTEXT=1M
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine FOLD=unset" ] && said "K31_PROMPT_FOLD: off with CONTEXT=1M"; } \
  && pass "CONTEXT=1M, config.env's 1: off with a plain line" || fail "ctxcfg (rc $RC): $ENG"
sed -i '/^K31_PROMPT_FOLD=/d' "$W/repo/config.env"
run ctxon default K31_PROMPT_FOLD=1 CONTEXT=1M
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "not offered with CONTEXT=1M"; } \
  && pass "K31_PROMPT_FOLD=1 in the environment with CONTEXT=1M: refused before anything starts" || fail "ctxon (rc $RC): $(echo "$OUT" | tail -1)"
for bad in "K31_PROMPT_FOLD=2" "K31_PROMPT_FOLD=on" "K31_PROMPT_FOLD=01"; do
  run bad default $bad
  { [ "$RC" != 0 ] && [ -z "$RUN" ]; } && pass "$bad: refused before anything starts ($(echo "$OUT" | tail -1 | cut -c1-60))" \
    || fail "$bad (rc $RC)"
done
[ $FAIL = 0 ] && echo "K31SH FOLD: ALL PASS" || echo "K31SH FOLD: SOME FAILED"
exit $FAIL
