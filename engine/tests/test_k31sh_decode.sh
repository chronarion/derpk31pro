#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: 2.0's decode settings in the shipped profiles. The profiles with
# the RTX (default, fast, quality, quality8) turn the decode kernels on (K31_KDA_CORE, K31_COMMIT_CUDA, K31_DRAFT_CAND,
# K31_RES_STREAM=2 with K31_MERGE_FAST and 152-block merges); the profiles without it (nortx, fast-nortx, quality-nortx)
# keep 1.13's; default and quality8 take the copies from CPU memory by layer (policy-stage-layers.json); every value from
# the caller wins, so each lever can be switched off alone and all of them together give 1.13's settings; a missing
# library of a kernel that is on stops the start with one line, and only then. Nothing starts: the stubs log their
# arguments.
#   engine/tests/test_k31sh_decode.sh [WORKDIR]     (WORKDIR: an empty folder; default mktemp)
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/model" "$W/native" "$W/hi2" "$W/draft" "$W/means" "$W/state"
# (a hi2-k2 record store's layout.json and 92 layers of sparse files of their real sizes: k31.sh's store check)
printf '{"format": "hi2-k2", "experts": 896, "record_bytes": 8527872, "lo2_record_bytes": 9289728, "codes_bytes": 8257536}\n' > "$W/hi2/layout.json"
for L in $(seq -w 1 92); do truncate -s $((896 * 8527872)) "$W/hi2/L$L.hi2"; truncate -s $((896 * 9289728)) "$W/hi2/L$L.lo2"; done
printf '{\n "media_proc_cfg": {"in_patch_limit": 65536, "patch_size": 14, "merge_kernel_size": 2}\n}\n' > "$W/model/preprocessor_config.json"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$W/repo/engine/"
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
  echo "env $k CORE=${K31_KDA_CORE-unset} COMMIT=${K31_COMMIT_CUDA-unset} CAND=${K31_DRAFT_CAND-unset} STREAM=${K31_RES_STREAM-unset} MERGE=${K31_MERGE_FAST-unset},${K31_MERGE_BLOCKS-unset},${K31_EXTRACT_BLOCKS-unset} POLICY=${K31_POLICY-unset}" >> "$STUB_LOG"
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
P=/engine/profiles
ON="CORE=1 COMMIT=1 CAND=1 STREAM=2 MERGE=1,152,152" OFF="CORE=0 COMMIT=0 CAND=0 STREAM=0 MERGE=0,1216,1216"
expect() {   # expect CASE PROFILE "SETTINGS" POLICY [VAR=VALUE ...]: a start of PROFILE hands the engine exactly these
  local c=$1 p=$2 set=$3 want="env engine $3 POLICY=$P/$4" pol=$4 a; shift 4
  run $c $p "$@"
  for a in K31_KDA_CORE K31_COMMIT_CUDA K31_DRAFT_CAND K31_RES_STREAM K31_MERGE_FAST K31_EXTRACT_BLOCKS K31_POLICY; do
    has "-e $a " || { fail "$c: $a is not passed to the engine"; return; }; done
  { [ "$RC" = 0 ] && [ "$ENG" = "$want" ]; } && pass "$c: $set, $pol" || fail "$c (rc $RC): $ENG, not $want; $(echo "$OUT" | tail -1)"
}
expect default default "$ON" policy-stage-layers.json
expect quality8 quality8 "$ON" policy-stage-layers.json
expect quality quality "$ON" policy-stage4.json
expect fast fast "$ON" policy-joint15.json
expect fast-nortx fast-nortx "$OFF" policy-nortx-t92-allrows.json
expect quality-nortx quality-nortx "$OFF" policy-nortx-stage4.json
expect nortx nortx "$OFF" policy-nortx-stage4.json
# one lever off at a time, then all: 1.13's settings
expect no-policy default "$ON" policy-stage8.json K31_POLICY=$P/policy-stage8.json
expect no-core default "CORE=0 COMMIT=1 CAND=1 STREAM=2 MERGE=1,152,152" policy-stage-layers.json K31_KDA_CORE=0
expect no-commit default "CORE=1 COMMIT=0 CAND=1 STREAM=2 MERGE=1,152,152" policy-stage-layers.json K31_COMMIT_CUDA=0
expect no-cand default "CORE=1 COMMIT=1 CAND=0 STREAM=2 MERGE=1,152,152" policy-stage-layers.json K31_DRAFT_CAND=0
expect no-stream default "CORE=1 COMMIT=1 CAND=1 STREAM=0 MERGE=0,1216,1216" policy-stage-layers.json \
  K31_RES_STREAM=0 K31_MERGE_FAST=0 K31_MERGE_BLOCKS=1216 K31_EXTRACT_BLOCKS=1216
expect all-off default "$OFF" policy-stage8.json K31_POLICY=$P/policy-stage8.json K31_KDA_CORE=0 K31_COMMIT_CUDA=0 \
  K31_DRAFT_CAND=0 K31_RES_STREAM=0 K31_MERGE_FAST=0 K31_MERGE_BLOCKS=1216 K31_EXTRACT_BLOCKS=1216
for f in policy-stage-layers.json policy-stage8.json; do
  [ -s "$SRC/engine/profiles/$f" ] && pass "$f ships beside the profiles" || fail "no $f"
done
# the libraries (a built tree has engine/band)
mkdir -p "$W/repo/engine/band"
L="libkdacore.so libkdacommit.so libdraftcand.so"
for f in $L; do : > "$W/repo/engine/band/$f"; done
run libs default
[ "$RC" = 0 ] && pass "a built tree starts" || fail "libs (rc $RC): $(echo "$OUT" | tail -1)"
for f in $L; do
  mv "$W/repo/engine/band/$f" "$W/$f"
  run no-$f default
  { [ "$RC" != 0 ] && [ -z "$RUN" ] && echo "$OUT" | grep -q "engine/band/$f is missing.*build.sh"; } \
    && pass "$f missing: no start, one line that says so" || fail "no-$f (rc $RC): $(echo "$OUT" | tail -1)"
  run nortx-no-$f nortx
  [ "$RC" = 0 ] && pass "$f missing: nortx, which does not use it, starts" || fail "nortx-no-$f (rc $RC): $(echo "$OUT" | tail -1)"
  mv "$W/$f" "$W/repo/engine/band/$f"
done
[ $FAIL = 0 ] && echo "K31SH DECODE: ALL PASS" || echo "K31SH DECODE: SOME FAILED"
exit $FAIL
