#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: 2.0's decode settings in the shipped profiles. The profiles with
# the RTX (default, fast, quality, quality8) turn the decode kernels on (K31_KDA_CORE, K31_COMMIT_CUDA, K31_DRAFT_CAND, K31_DSA_CHAIN,
# K31_RES_STREAM=2 with K31_MERGE_FAST and 152-block merges) and MegaMoE's trims (K31_MM_K2, K31_MM_K2D, K31_MM_LEAN); the
# profiles without it (nortx, fast-nortx, quality-nortx) keep 1.13's; default and quality8 take the copies from CPU memory
# by layer (policy-stage-layers.json). Every value from the caller wins, so each lever can be switched off alone and all
# of them together give 1.13's settings; config.env's values are kept. MegaMoE's three are built on each other: turning one
# off turns off what the profile puts on top of it, another build asked for turns off all three, and only what the
# environment itself asks for is refused. A missing library of a kernel that is on stops the start with one line, and only
# then. Nothing starts: the stubs log their arguments.
#   engine/tests/test_k31sh_decode.sh [WORKDIR]     (WORKDIR: an empty folder; default mktemp)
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
  echo "env $k CORE=${K31_KDA_CORE-unset} COMMIT=${K31_COMMIT_CUDA-unset} CAND=${K31_DRAFT_CAND-unset} DSA=${K31_DSA_CHAIN-unset} STREAM=${K31_RES_STREAM-unset} MERGE=${K31_MERGE_FAST-unset},${K31_MERGE_BLOCKS-unset},${K31_EXTRACT_BLOCKS-unset} MM=${K31_MM_K2-unset},${K31_MM_K2D-unset},${K31_MM_LEAN-unset},${K31_MM_GATE_LATE-unset} POLICY=${K31_POLICY-unset}" >> "$STUB_LOG"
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
ON="CORE=1 COMMIT=1 CAND=1 DSA=1 STREAM=2 MERGE=1,152,152 MM=1,1,1,unset" OFF="CORE=0 COMMIT=0 CAND=0 DSA=0 STREAM=0 MERGE=0,1216,1216 MM=0,0,0,unset"
on() { local s=$ON x; for x in "$@"; do s=$(echo "$s" | sed -E "s/${x%%=*}=[^ ]+/$x/"); done; echo "$s"; }      # ON but for these
IN=/usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include/deep_gemm
O=$W/repo/engine/overlay
declare -A HDR=([lean]=$W/state/megamoe_k2d_l [k2d]=$O/megamoe_k31_k2d/include/deep_gemm [k2]=$O/megamoe_k31_k2/include/deep_gemm
  [served]=$O/megamoe_k31/include/deep_gemm [k]=$O/megamoe_k31_k/include/deep_gemm [k2b15]=$W/state/megamoe_k2_b15)
mounts() {   # mounts BUILD: the two headers MegaMoE is compiled from
  [ "$1" = none ] && { ! has "$IN/"; return; }
  has "${HDR[$1]}/impls/sm100_fp8_fp4_mega_moe_situ.cuh:$IN/impls/sm100_fp8_fp4_mega_moe_situ.cuh:ro" \
    && has "${HDR[$1]}/scheduler/mega_moe.cuh:$IN/scheduler/mega_moe.cuh:ro"; }
expect() {   # expect CASE PROFILE "SETTINGS" POLICY BUILD [VAR=VALUE ...]: a start of PROFILE hands the engine exactly these
  local c=$1 p=$2 set=$3 want="env engine $3 POLICY=$P/$4" pol=$4 h=$5 a; shift 5
  run $c $p "$@"
  for a in K31_KDA_CORE K31_COMMIT_CUDA K31_DRAFT_CAND K31_DSA_CHAIN K31_RES_STREAM K31_MERGE_FAST K31_EXTRACT_BLOCKS K31_POLICY; do
    has "-e $a " || { fail "$c: $a is not passed to the engine"; return; }; done
  mounts $h || { fail "$c: not the $h headers: $(echo "$RUN" | grep -o "[^ ]*mega_moe[^ ]*" | head -1)"; return; }
  { [ "$RC" = 0 ] && [ "$ENG" = "$want" ]; } && pass "$c: $set, $pol, MegaMoE $h" || fail "$c (rc $RC): $ENG, not $want; $(echo "$OUT" | tail -1)"
}
expect default default "$ON" policy-stage-layers.json lean
grep -q "MegaMoE: the K2D build (DRP_K2D 2, DRP_LEAN 15) from $W/state/megamoe_k2d_l" "$W/default.out" && pass "  one line names the build" || fail "default: no MegaMoE line"
expect quality8 quality8 "$ON" policy-stage-layers.json lean
expect quality quality "$ON" policy-stage4.json lean
expect fast fast "$ON" policy-joint15.json lean
expect fast-nortx fast-nortx "$OFF" policy-nortx-t92-allrows.json served
expect quality-nortx quality-nortx "$OFF" policy-nortx-stage4.json served
expect nortx nortx "$OFF" policy-nortx-stage4.json served
# one lever off at a time, then all: 1.13's settings
L=policy-stage-layers.json NOMERGE="K31_RES_STREAM=0 K31_MERGE_FAST=0 K31_MERGE_BLOCKS=1216 K31_EXTRACT_BLOCKS=1216"
expect no-policy default "$ON" policy-stage8.json lean K31_POLICY=$P/policy-stage8.json
expect no-core default "$(on CORE=0)" $L lean K31_KDA_CORE=0
expect no-commit default "$(on COMMIT=0)" $L lean K31_COMMIT_CUDA=0
expect no-cand default "$(on CAND=0)" $L lean K31_DRAFT_CAND=0
expect no-dsa default "$(on DSA=0)" $L lean K31_DSA_CHAIN=0
expect no-stream default "$(on STREAM=0 MERGE=0,1216,1216)" $L lean $NOMERGE
expect no-lean default "$(on MM=1,1,0,unset)" $L k2d K31_MM_LEAN=0
expect no-k2d default "$(on MM=1,0,0,unset)" $L k2 K31_MM_K2D=0
expect no-k2 default "$(on MM=0,0,0,unset)" $L served K31_MM_K2=0
grep -q "MegaMoE: the profile's K31_MM_K2D K31_MM_LEAN off" "$W/no-k2.out" && pass "  one line says what else went off" || fail "no-k2: $(grep MegaMoE "$W/no-k2.out")"
expect all-off default "$OFF" policy-stage8.json served K31_POLICY=$P/policy-stage8.json K31_KDA_CORE=0 K31_COMMIT_CUDA=0 K31_DRAFT_CAND=0 $NOMERGE K31_MM_K2=0 K31_DSA_CHAIN=0
expect fp8i4 default "$(on DSA=0)" $L lean KV_FORMAT=fp8i4
grep -q "decode path with KV_FORMAT=fp8i4 (K31_DSA_CHAIN needs fp8)" "$W/fp8i4.out" && pass "  one line says why" || fail "fp8i4: no line"
# MegaMoE's other builds, asked for in the environment: the profile's three step aside
expect k-build default "$(on MM=0,0,0,unset)" $L k K31_MM_ALLT=1
expect no-fork default "$(on MM=0,0,0,unset)" $L none MEGAMOE_FORK=
expect k2-bits default "$(on MM=1,0,0,unset)" $L k2b15 K31_MM_K2_BITS=15
expect nortx-on fast-nortx "$(echo "$OFF" | sed "s/MM=0,0,0/MM=1,1,1/")" policy-nortx-t92-allrows.json lean K31_MM_K2=1 K31_MM_K2D=1 K31_MM_LEAN=1
refused() { local c=$1 word=$2; shift 2; run $c default "$@"   # refused CASE WORDS VAR=VALUE...: asked for and does not go together
  { [ "$RC" != 0 ] && [ -z "$RUN" ] && echo "$OUT" | grep -q "$word"; } && pass "$*: refused before anything starts" || fail "$c (rc $RC): $(echo "$OUT" | tail -1)"; }
refused lean-alone "K31_MM_LEAN needs K31_MM_K2D=1" K31_MM_K2D=0 K31_MM_LEAN=1
refused k2d-alone "K31_MM_K2D needs K31_MM_K2=1" K31_MM_K2=0 K31_MM_K2D=1
refused k2-and-k "separate builds" K31_MM_K2=1 K31_MM_ALLT=1
refused k2-no-fork "K31_MM_K2 needs MEGAMOE_FORK=1" K31_MM_K2=1 MEGAMOE_FORK=
# config.env's values are kept over the profile's
cp "$W/repo/config.env" "$W/config.env"; printf "K31_KDA_CORE=0\nK31_MM_LEAN=0\nK31_RES_STREAM=0\n" >> "$W/repo/config.env"
expect config default "$(on CORE=0 STREAM=0 MM=1,1,0,unset)" $L k2d
cp "$W/config.env" "$W/repo/config.env"
for f in policy-stage-layers.json policy-stage8.json; do
  [ -s "$SRC/engine/profiles/$f" ] && pass "$f ships beside the profiles" || fail "no $f"
done
# the libraries (a built tree has engine/band)
mkdir -p "$W/repo/engine/band"
LIBS="libkdacore.so libkdacommit.so libdraftcand.so libdsaq.so"
for f in $LIBS; do : > "$W/repo/engine/band/$f"; done
run libs default
[ "$RC" = 0 ] && pass "a built tree starts" || fail "libs (rc $RC): $(echo "$OUT" | tail -1)"
for f in $LIBS; do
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
