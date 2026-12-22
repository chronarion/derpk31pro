#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: where the experts in GPU memory come from (K31_EXACT_SRC,
# since 1.8). NATIVE set and K31_EXACT_SRC unset: the official checkpoint, the docker commands byte for byte those of
# release 1.7's k31.sh (when git can show it). NATIVE unset: the record store: no /native mount and no K31_NATIVE,
# K31_EXACT_SRC=store reaches the container and one line says so; the same with K31_EXACT_SRC=store beside NATIVE
# (NATIVE is then neither mounted nor checked), and from config.env without export. Refused before anything starts,
# each with a plain line: K31_EXACT_SRC=native without NATIVE, NATIVE pointing at nothing, a record store without
# layout.json, in another format than the profile's (a hi2-k1 store for the shipped profiles) or one the engine does
# not read, or with a layer's lo2 or hi2 file missing or short (the line names the layers and the command that writes
# them), a profile that does not run mode staged, another value. The store check (one stat per file) is timed: under
# 5 s. The record stores are sparse files of the real sizes (no disk space). Nothing starts: the stubs log their
# arguments.
#   engine/tests/test_k31sh_exactsrc.sh [WORKDIR]     (WORKDIR: an empty folder; default mktemp)
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/repo/tools/runner/universes" "$W/model" "$W/native" "$W/draft" "$W/means" "$W/state"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$SRC/engine/overlay" "$W/repo/engine/"
mkdir -p "$W/repo/engine/k31_engine"; cp "$SRC/engine/k31_engine/storefiles.py" "$W/repo/engine/k31_engine/"
printf 'export K31_MODE=hbm DRAFTS=4\n' > "$W/repo/engine/profiles/plainhbm.env"   # (a profile in mode hbm)
store() {   # store DIR [skip-file...]: a hi2-k2 record store's layout.json and 92 layers of sparse files, real sizes
  local d=$1 L; shift; mkdir -p "$d"
  printf '{"format": "%s", "experts": 896, "record_bytes": %d, "lo2_record_bytes": 9289728, "codes_bytes": 8257536}\n' \
    ${FMT:-hi2-k2} $([ "${FMT:-hi2-k2}" = hi2-k1 ] && echo 9289728 || echo 8527872) > "$d/layout.json"
  local R=$([ "${FMT:-hi2-k2}" = hi2-k1 ] && echo 9289728 || echo 8527872)
  for L in $(seq -w 1 92); do truncate -s $((896 * R)) "$d/L$L.hi2"; truncate -s $((896 * 9289728)) "$d/L$L.lo2"; done
  for f in "$@"; do rm -f "$d/$f"; done
}
store "$W/hi2"
store "$W/hi2-nolo2" L05.lo2 L06.lo2 L07.lo2 L40.lo2
store "$W/hi2-short"; truncate -s $((895 * 9289728)) "$W/hi2-short/L37.lo2"
store "$W/hi2-nohi2" L12.hi2
store "$W/hi2-nolayout" layout.json
FMT=hi2-k1 store "$W/hi2-k1"
FMT=hi2-k9 store "$W/hi2-k9"
config() { cat > "$W/$1/config.env" <<EOC
MODEL=$W/model
HI2_DIR=${HI:-$W/hi2}
DRAFT=$W/draft
MEANS_DIR=$W/means
STATE=$W/state
KLD_DIR=$W/state/kl
PORT=8199
KV_HOST_GB=0
${2:-}
EOC
}
cat > "$W/bin/docker" <<'EOS'
#!/bin/bash
echo "docker $*" >> "$STUB_LOG"
case "$1" in run) echo fake-id;; inspect) if [ "${2:-}" = -f ]; then echo running; else exit 1; fi;; esac
exit 0
EOS
cat > "$W/bin/curl" <<'EOS'
#!/bin/bash
case "$*" in
  *http_code*) printf 200 ;;
  *chat/completions*) echo '{"choices":[{"index":0,"finish_reason":"length","message":{"content":"1 2 3"}}],"usage":{"completion_tokens":3}}' ;;
  *) echo '{"data":[]}' ;;
esac
EOS
cat > "$W/bin/nvidia-smi" <<'EOS'
#!/bin/bash
echo "GPU-00000000-1111-2222-3333-444444444444, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
echo "GPU-55555555-6666-7777-8888-999999999999, NVIDIA GB300"
EOS
chmod +x "$W/bin/"*
printf 'MemTotal:       %d kB\nMemFree:        1000 kB\nMemAvailable:   %d kB\n' $((494 << 20)) $((100 << 20)) > "$W/meminfo"
FAIL=0
run() { local case=$1 tree=$2 prof=$3; shift 3; export STUB_LOG=$W/$case.log; : > "$STUB_LOG"
  OUT=$(env -i HOME="$HOME" PATH="$W/bin:/usr/bin:/bin" STUB_LOG="$STUB_LOG" MEMINFO="$W/meminfo" WARM_LENGTHS=0 "$@" bash "$W/$tree/engine/k31.sh" up "$prof" 2>&1); RC=$?
  RUN=$(grep '^docker run ' "$STUB_LOG" | grep -v -- '-m band.sidecar' || true); echo "$OUT" > "$W/$case.out"; }
has() { case "$RUN" in *"$1"*) return 0;; esac; return 1; }
said() { case "$OUT" in *"$1"*) return 0;; esac; return 1; }
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }
nothing_started() { [ "$RC" != 0 ] && [ -z "$(grep '^docker run ' "$STUB_LOG")" ]; }

config repo "NATIVE=$W/native"
if git -C "$SRC" cat-file -e v1.7:engine/k31.sh 2>/dev/null; then
  mkdir -p "$W/repo17/engine" "$W/repo17/tools/runner/universes"
  git -C "$SRC" show v1.7:engine/k31.sh > "$W/repo17/engine/k31.sh"; cp -r "$SRC/engine/profiles" "$W/repo17/engine/"
  config repo17 "NATIVE=$W/native"
  for p in fast default nortx fast-nortx; do
    run r17-$p repo17 $p K31_MM_K2=0; A=$(echo "$RUN" | sed "s#$W/repo17#TREE#g")
    run r18-$p repo $p K31_MM_K2=0; B=$(echo "$RUN" | sed "s#$W/repo#TREE#g")
    { [ -n "$A" ] && [ "$A" = "$B" ]; } && pass "profile $p, NATIVE set, K31_EXACT_SRC unset: docker commands byte for byte as release 1.7's k31.sh" \
      || fail "$p differs from 1.7: $(diff <(echo "$A" | tr ' ' '\n') <(echo "$B" | tr ' ' '\n') | head -6 | tr '\n' ' ')"
  done
else
  echo "SKIP the comparison with release 1.7's k31.sh (git cannot show v1.7:engine/k31.sh here)"
fi
run nat repo default
{ [ "$RC" = 0 ] && has "-v $W/native:/native:ro" && has "-e K31_NATIVE=/native" && ! has K31_EXACT_SRC \
  && said "experts in GPU memory: read from the official checkpoint (NATIVE)"; } \
  && pass "NATIVE set: the checkpoint mounted, K31_NATIVE set, no K31_EXACT_SRC, one line" || fail "nat (rc $RC): $(echo "$OUT" | tail -2 | tr '\n' ' ')"

config repo
run store repo default
A=$(grep '^docker run ' "$W/nat.log" | grep -v -- '-m band.sidecar' | sed "s# -v $W/native:/native:ro##; s# -e K31_NATIVE=/native##")
B=$(echo "$RUN" | sed "s# -e K31_EXACT_SRC##")
d=$(diff <(echo "$A" | tr ' ' '\n') <(echo "$B" | tr ' ' '\n') | grep '^[<>]' | head -6 | tr '\n' ' ')
{ [ "$RC" = 0 ] && ! has /native && ! has K31_NATIVE && has "-e K31_EXACT_SRC " && [ -n "$A" ] && [ "$A" = "$B" ] \
  && said "experts in GPU memory: rebuilt from the record store's hi2 + lo2 records, the same bits as the official checkpoint (92 layers, hi2-k2, hi2 + lo2 records complete" \
  && ! said "NATIVE is set"; } \
  && pass "NATIVE unset: the record store (default); no checkpoint mount, K31_EXACT_SRC=store in the container, nothing else changed, one line" \
  || fail "store (rc $RC): $d | $(echo "$OUT" | grep -E 'experts|missing|record' | tr '\n' ' ')"
t0=$(date +%s%N); python3 -I "$W/repo/engine/k31_engine/storefiles.py" "$W/hi2" > /dev/null; rc=$?; t1=$(date +%s%N)
ms=$(( (t1 - t0) / 1000000 ))
{ [ $rc = 0 ] && [ "$ms" -lt 5000 ]; } && pass "  the store check (184 files) took $ms ms (under 5 s)" || fail "store check: rc $rc, $ms ms"
STORE=$RUN
run storecfg repo default K31_EXACT_SRC=store
{ [ "$RC" = 0 ] && [ "$RUN" = "$STORE" ]; } && pass "K31_EXACT_SRC=store from the environment: the same docker commands" || fail "storecfg (rc $RC)"
config repo "K31_EXACT_SRC=store"
run storecfg2 repo default
{ [ "$RC" = 0 ] && [ "$RUN" = "$STORE" ]; } && pass "K31_EXACT_SRC=store in config.env (no export): reaches the container" || fail "storecfg2 (rc $RC)"
config repo "NATIVE=$W/native
K31_EXACT_SRC=store"
run storenat repo default
{ [ "$RC" = 0 ] && [ "$RUN" = "$STORE" ] && said "NATIVE is set but not read (K31_EXACT_SRC=store)"; } \
  && pass "K31_EXACT_SRC=store beside NATIVE: the checkpoint neither mounted nor read, one line says so" || fail "storenat (rc $RC)"
config repo "NATIVE=$W/gone
K31_EXACT_SRC=store"
run storegone repo default
{ [ "$RC" = 0 ] && [ "$RUN" = "$STORE" ]; } && pass "K31_EXACT_SRC=store with NATIVE pointing at a deleted checkpoint: starts" || fail "storegone (rc $RC)"
config repo "NATIVE=$W/gone"
run gone repo default
{ nothing_started && said "NATIVE=$W/gone (the official checkpoint) does not exist" && said "remove the NATIVE line from config.env"; } \
  && pass "NATIVE pointing at nothing: refused, the line says to remove NATIVE to use the record store" || fail "gone (rc $RC): $(echo "$OUT" | tail -1)"
config repo
run natnone repo default K31_EXACT_SRC=native
{ nothing_started && said "K31_EXACT_SRC=native needs NATIVE" && said "leave K31_EXACT_SRC unset"; } \
  && pass "K31_EXACT_SRC=native without NATIVE: refused with a plain line" || fail "natnone (rc $RC): $(echo "$OUT" | tail -1)"
run bogus repo default K31_EXACT_SRC=both
{ nothing_started && said "K31_EXACT_SRC=both: native reads"; } && pass "another value: refused with a plain line" || fail "bogus (rc $RC)"
run hbm repo plainhbm
{ nothing_started && said "needs K31_MODE=staged, which every shipped profile sets"; } \
  && pass "the record store with a profile in mode hbm: refused with a plain line" || fail "hbm (rc $RC): $(echo "$OUT" | tail -1)"
HI=$W/hi2-nolo2 config repo
run nolo2 repo default
{ nothing_started && said "no lo2 file for 4 of 92 layers (L05-L07, L40)" && said "run_build_store.sh --format hi2-k2 --parts lo2" \
  && said "set NATIVE to it in config.env"; } \
  && pass "lo2 files missing: refused; the line names the layers, the command that writes them, and NATIVE" || fail "nolo2 (rc $RC): $(echo "$OUT" | tail -1)"
HI=$W/hi2-short config repo
run short repo default
{ nothing_started && said "1 file is shorter than its 896 records: L37.lo2 (8.31 GB of 8.32 GB)" && said "--parts lo2"; } \
  && pass "a lo2 file one record short: refused, the file named" || fail "short (rc $RC): $(echo "$OUT" | tail -1)"
HI=$W/hi2-nohi2 config repo
run nohi2 repo default
{ nothing_started && said "no hi2 file for 1 of 92 layers (L12)" && said "--parts hi2,lo2"; } \
  && pass "a hi2 file missing: refused, both parts named" || fail "nohi2 (rc $RC): $(echo "$OUT" | tail -1)"
HI=$W/hi2-nolayout config repo
run nolayout repo default
{ nothing_started && said "is not a complete record store: there is no layout.json"; } \
  && pass "no layout.json: refused with a plain line" || fail "nolayout (rc $RC): $(echo "$OUT" | tail -1)"
HI=$W/hi2-k1 config repo
run k1 repo default
{ nothing_started && said "is a hi2-k1 record store, but this profile's maps are sized for hi2-k2" && said "download it from Hugging Face" \
  && said "convert_store.py"; } \
  && pass "a hi2-k1 store with a shipped profile (K31_REC_FMT=hi2-k2): refused, the line says where to get a hi2-k2 store" \
  || fail "k1 (rc $RC): $(echo "$OUT" | tail -1)"
run k1plain repo plainhbm K31_MODE=staged
{ [ "$RC" = 0 ] && said "(92 layers, hi2-k1, hi2 + lo2 records complete"; } \
  && pass "a hi2-k1 store with a profile that asks for no format: accepted" || fail "k1plain (rc $RC): $(echo "$OUT" | tail -1)"
HI=$W/hi2-k9 config repo
run k9 repo default
{ nothing_started && said "holds records of the format 'hi2-k9', which this engine does not read"; } \
  && pass "a store in a format the engine does not read: refused with a plain line" || fail "k9 (rc $RC): $(echo "$OUT" | tail -1)"
HI=$W/hi2-nolo2 config repo "NATIVE=$W/native"
run natnolo2 repo default
{ [ "$RC" = 0 ] && has "-v $W/native:/native:ro"; } && pass "NATIVE set: a store without lo2 files starts as before (no store check)" || fail "natnolo2 (rc $RC)"
config repo
[ $FAIL = 0 ] && echo "K31SH EXACT_SRC: ALL PASS" || echo "K31SH EXACT_SRC: FAILED"
exit $FAIL
