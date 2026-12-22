#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: K31_RES_PROMPT_PRICE in the shipped profiles (1.12). The
# profiles with the RTX (default, fast, quality, quality8) hand the engine /engine/profiles/price-prompt-2bit.json, the
# profiles without it (nortx, fast-nortx) 0 (off: one move a layer at a time, as 1.11); a value from the caller wins
# (0, or another table); the table the profiles name ships beside them. Nothing starts: the stubs log their arguments.
#   engine/tests/test_k31sh_price.sh [WORKDIR]     (WORKDIR: an empty folder; default mktemp)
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
  echo "env $k PRICE=${K31_RES_PROMPT_PRICE-unset}" >> "$STUB_LOG"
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
T=/engine/profiles/price-prompt-2bit.json
for p in default fast quality quality8; do
  run $p $p
  { [ "$RC" = 0 ] && has "-e K31_RES_PROMPT_PRICE " && [ "$ENG" = "env engine PRICE=$T" ]; } \
    && pass "$p: the engine gets $T" || fail "$p (rc $RC): $ENG $(echo "$OUT" | tail -2 | tr '\n' ' ')"
done
for p in nortx fast-nortx; do
  run $p $p
  { [ "$RC" = 0 ] && has "-e K31_RES_PROMPT_PRICE " && [ "$ENG" = "env engine PRICE=0" ]; } \
    && pass "$p: 0 (off, one move a layer at a time)" || fail "$p (rc $RC): $ENG $(echo "$OUT" | tail -2 | tr '\n' ' ')"
done
run off default K31_RES_PROMPT_PRICE=0
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine PRICE=0" ]; } && pass "default with K31_RES_PROMPT_PRICE=0 from the caller: off" \
  || fail "off (rc $RC): $ENG"
run other fast K31_RES_PROMPT_PRICE=/engine/profiles/other.json
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine PRICE=/engine/profiles/other.json" ]; } \
  && pass "fast with another table from the caller: the caller's" || fail "other (rc $RC): $ENG"
run on fast-nortx K31_RES_PROMPT_PRICE=$T
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine PRICE=$T" ]; } && pass "fast-nortx with the table from the caller: on" \
  || fail "on (rc $RC): $ENG"
[ -s "$SRC/engine/profiles/price-prompt-2bit.json" ] && pass "the table ships beside the profiles" || fail "no price-prompt-2bit.json"
[ $FAIL = 0 ] && echo "K31SH PRICE: ALL PASS" || echo "K31SH PRICE: SOME FAILED"
exit $FAIL
