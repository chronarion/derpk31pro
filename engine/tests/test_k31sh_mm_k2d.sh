#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed (K2D, from DerpK31Duo: K31_MM_K2D / K31_MM_K2D_BITS):
# which fork headers `up` mounts. With K31_MM_K2=1 the K2 build's (overlay/megamoe_k31_k2); with K31_MM_K2D=1 on top the
# K2D build's (overlay/megamoe_k31_k2d), the only other difference in the command line being the flag itself; with
# K31_MM_K2D_BITS=N a copy in the state folder whose kernel header is the K2D one with "#define DRP_K2D N" in front;
# without K31_MM_K2=1, with K31_MM_K2_BITS, with bits out of range or bits without the flag, a refusal before anything
# starts. K31_MM_GATE_LATE=N on K31_MM_K2D=1: such a copy with "#define DRP_GATE_LATE N" (and the bits' line, if given); 0: the
# K2D build as without it; over 8, or without K31_MM_K2D=1: refused. K31_MM_LEAN=1 likewise ("#define DRP_LEAN 15"). Nothing
# starts: the stubs log their arguments; k31.sh runs from a copy under WORKDIR.
#   engine/tests/test_k31sh_mm_k2d.sh [WORKDIR]     (WORKDIR: an empty folder; default mktemp)
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/repo/tools/runner/universes" "$W/model" "$W/native" "$W/hi2" "$W/draft" "$W/means" "$W/state"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$W/repo/engine/"
mkdir -p "$W/repo/engine/overlay"; cp -r "$SRC/engine/overlay/megamoe_k31_k2" "$SRC/engine/overlay/megamoe_k31_k2d" "$W/repo/engine/overlay/"
printf 'export K31_MODE=staged\n' > "$W/repo/engine/profiles/nofork.env"      # (a profile without the fork headers)
printf '. "$(dirname "${BASH_SOURCE[0]}")/fast.env"\nunset K31_MM_K2 K31_MM_K2D K31_MM_LEAN\n' > "$W/repo/engine/profiles/bare.env"   # (fast without the trims it turns on since 2.0)
cat > "$W/repo/config.env" <<EOC
NATIVE=$W/native
MODEL=$W/model
HI2_DIR=$W/hi2
DRAFT=$W/draft
MEANS_DIR=$W/means
STATE=$W/state
KLD_DIR=$W/state/kl
RUNNER_IMG=derpk31pro-runner:0.2
PORT=8199
KDA_RECOVER=0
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
echo "GPU-00000000-0000-0000-0000-000000000060, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
echo "GPU-00000000-0000-0000-0000-0000000000b3, NVIDIA GB300"
EOS
chmod +x "$W/bin/"*
FAIL=0
run() { local case=$1 prof=$2; shift 2; export STUB_LOG=$W/$case.log; : > "$STUB_LOG"
  OUT=$(env -i HOME="$HOME" PATH="$W/bin:/usr/bin:/bin" STUB_LOG="$STUB_LOG" "$@" bash "$W/repo/engine/k31.sh" up "$prof" 2>&1); RC=$?
  RUN=$(grep '^docker run ' "$STUB_LOG" | grep -v -- '-m band.sidecar' || true); echo "$OUT" > "$W/$case.out"; }
has() { case "$RUN" in *"$1"*) return 0;; esac; return 1; }
P=/usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include/deep_gemm
K=overlay/megamoe_k31_k2d/include/deep_gemm
run k2 bare K31_MM_K2=1
[ "$RC" = 0 ] && has "overlay/megamoe_k31_k2/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_situ.cuh:$P/impls/sm100_fp8_fp4_mega_moe_situ.cuh:ro" \
  && ! has megamoe_k31_k2d && ! has megamoe_k2d_b && echo "PASS fast with K31_MM_K2=1 alone: the K2 build's two headers" \
  || { echo "FAIL k2 (rc $RC): $RUN"; FAIL=1; }
K2RUN=$RUN
run k2d bare K31_MM_K2=1 K31_MM_K2D=1
[ "$RC" = 0 ] && has "$K/impls/sm100_fp8_fp4_mega_moe_situ.cuh:$P/impls/sm100_fp8_fp4_mega_moe_situ.cuh:ro" \
  && has "$K/scheduler/mega_moe.cuh:$P/scheduler/mega_moe.cuh:ro" && grep -q "the K2D build (DRP_K2D 2)" "$W/k2d.out" \
  && echo "PASS fast with K31_MM_K2=1 K31_MM_K2D=1: the K2D build's two headers (DRP_K2D 2)" || { echo "FAIL k2d (rc $RC): $RUN"; FAIL=1; }
a=$(echo "$K2RUN" | tr ' ' '\n' | grep -v '^$' | sort)
b=$(echo "$RUN" | sed 's#megamoe_k31_k2d/#megamoe_k31_k2/#g; s/ -e K31_MM_K2D / /' | tr ' ' '\n' | grep -v '^$' | sort)
[ "$a" = "$b" ] && echo "PASS   the two command lines differ only by the headers' folder and the flag" \
  || { echo "FAIL other differences: $(diff <(echo "$a") <(echo "$b") | head -6 | tr '\n' ' ')"; FAIL=1; }
run k2db7 bare K31_MM_K2=1 K31_MM_K2D=1 K31_MM_K2D_BITS=7
H=$W/state/megamoe_k2d_b7
[ "$RC" = 0 ] && has "$H/impls/sm100_fp8_fp4_mega_moe_situ.cuh:$P/impls/sm100_fp8_fp4_mega_moe_situ.cuh:ro" \
  && has "$H/scheduler/mega_moe.cuh:$P/scheduler/mega_moe.cuh:ro" \
  && [ "$(head -1 $H/impls/sm100_fp8_fp4_mega_moe_situ.cuh)" = "#define DRP_K2D 7" ] \
  && cmp -s <(tail -n +2 $H/impls/sm100_fp8_fp4_mega_moe_situ.cuh) "$SRC/engine/$K/impls/sm100_fp8_fp4_mega_moe_situ.cuh" \
  && cmp -s $H/scheduler/mega_moe.cuh "$SRC/engine/$K/scheduler/mega_moe.cuh" \
  && echo "PASS K31_MM_K2D_BITS=7: the K2D headers with #define DRP_K2D 7 in front, from the state folder" \
  || { echo "FAIL k2db7 (rc $RC): $RUN"; FAIL=1; }
run k2db10 bare K31_MM_K2=1 K31_MM_K2D=1 K31_MM_K2D_BITS=10
H=$W/state/megamoe_k2d_b10
[ "$RC" = 0 ] && has "$H/impls/sm100_fp8_fp4_mega_moe_situ.cuh:$P/impls/sm100_fp8_fp4_mega_moe_situ.cuh:ro" \
  && [ "$(head -1 $H/impls/sm100_fp8_fp4_mega_moe_situ.cuh)" = "#define DRP_K2D 10" ] \
  && cmp -s <(tail -n +2 $H/impls/sm100_fp8_fp4_mega_moe_situ.cuh) "$SRC/engine/$K/impls/sm100_fp8_fp4_mega_moe_situ.cuh" \
  && echo "PASS K31_MM_K2D_BITS=10: the warm pass (bit 8) on the default bits, #define DRP_K2D 10 in front" \
  || { echo "FAIL k2db10 (rc $RC): $RUN"; FAIL=1; }
gate() {   # gate CASE FOLDER LINES...: the K2D headers with these #define lines in front, from the state folder
  local h=$W/state/$2 n=$(($# - 2)) c=$1; shift 2
  [ "$RC" = 0 ] && has "$h/impls/sm100_fp8_fp4_mega_moe_situ.cuh:$P/impls/sm100_fp8_fp4_mega_moe_situ.cuh:ro" \
    && has "$h/scheduler/mega_moe.cuh:$P/scheduler/mega_moe.cuh:ro" \
    && [ "$(head -$n $h/impls/sm100_fp8_fp4_mega_moe_situ.cuh)" = "$(printf '%s\n' "$@")" ] \
    && cmp -s <(tail -n +$((n + 1)) $h/impls/sm100_fp8_fp4_mega_moe_situ.cuh) "$SRC/engine/$K/impls/sm100_fp8_fp4_mega_moe_situ.cuh" \
    && cmp -s $h/scheduler/mega_moe.cuh "$SRC/engine/$K/scheduler/mega_moe.cuh" \
    && echo "PASS $c: the K2D headers with '$(printf '%s; ' "$@")' in front, from the state folder" \
    || { echo "FAIL $c (rc $RC): $RUN"; FAIL=1; }; }
run k2dg1 bare K31_MM_K2=1 K31_MM_K2D=1 K31_MM_GATE_LATE=1
gate K31_MM_GATE_LATE=1 megamoe_k2d_g1 "#define DRP_GATE_LATE 1"
grep -q "the K2D build (DRP_K2D 2, DRP_GATE_LATE 1) from $W/state/megamoe_k2d_g1" "$W/k2dg1.out" && has "-e K31_MM_GATE_LATE" \
  && echo "PASS   its line names the gate, and the engine gets the setting" || { echo "FAIL k2dg1's line: $(grep -a MegaMoE $W/k2dg1.out)"; FAIL=1; }
run k2db10g2 bare K31_MM_K2=1 K31_MM_K2D=1 K31_MM_K2D_BITS=10 K31_MM_GATE_LATE=2
gate "K31_MM_K2D_BITS=10 K31_MM_GATE_LATE=2" megamoe_k2d_b10_g2 "#define DRP_K2D 10" "#define DRP_GATE_LATE 2"
run k2dl bare K31_MM_K2=1 K31_MM_K2D=1 K31_MM_LEAN=1
gate K31_MM_LEAN=1 megamoe_k2d_l "#define DRP_LEAN 15"
run k2dg1l bare K31_MM_K2=1 K31_MM_K2D=1 K31_MM_GATE_LATE=1 K31_MM_LEAN=1
gate "K31_MM_GATE_LATE=1 K31_MM_LEAN=1" megamoe_k2d_g1_l "#define DRP_GATE_LATE 1" "#define DRP_LEAN 15"
grep -q "the K2D build (DRP_K2D 2, DRP_GATE_LATE 1, DRP_LEAN 15) from " "$W/k2dg1l.out" \
  && echo "PASS   its line names both" || { echo "FAIL k2dg1l's line: $(grep -a MegaMoE $W/k2dg1l.out)"; FAIL=1; }
run k2dl2 bare K31_MM_K2=1 K31_MM_K2D=1 K31_MM_LEAN=2
[ "$RC" != 0 ] && [ -z "$RUN" ] && grep -q "K31_MM_LEAN=2: 1 " "$W/k2dl2.out" \
  && echo "PASS K31_MM_LEAN=2: refused before anything starts" || { echo "FAIL k2dl2 (rc $RC): $(tail -2 $W/k2dl2.out)"; FAIL=1; }
run lonly bare K31_MM_K2=1 K31_MM_LEAN=1
[ "$RC" != 0 ] && [ -z "$RUN" ] && grep -q "K31_MM_LEAN needs K31_MM_K2D=1" "$W/lonly.out" \
  && echo "PASS K31_MM_LEAN without K31_MM_K2D: refused before anything starts" || { echo "FAIL lonly (rc $RC): $(tail -2 $W/lonly.out)"; FAIL=1; }
run k2dg0 bare K31_MM_K2=1 K31_MM_K2D=1 K31_MM_GATE_LATE=0 K31_MM_LEAN=0
[ "$RC" = 0 ] && has "$K/impls/sm100_fp8_fp4_mega_moe_situ.cuh:$P/impls/sm100_fp8_fp4_mega_moe_situ.cuh:ro" && ! has megamoe_k2d_ \
  && echo "PASS K31_MM_GATE_LATE=0 K31_MM_LEAN=0: the K2D build's own headers" || { echo "FAIL k2dg0 (rc $RC): $RUN"; FAIL=1; }
run k2dg9 bare K31_MM_K2=1 K31_MM_K2D=1 K31_MM_GATE_LATE=9
[ "$RC" != 0 ] && [ -z "$RUN" ] && grep -q "K31_MM_GATE_LATE=9: 0-8" "$W/k2dg9.out" \
  && echo "PASS K31_MM_GATE_LATE=9: refused before anything starts" || { echo "FAIL k2dg9 (rc $RC): $(tail -2 $W/k2dg9.out)"; FAIL=1; }
run g1only bare K31_MM_K2=1 K31_MM_GATE_LATE=1
[ "$RC" != 0 ] && [ -z "$RUN" ] && grep -q "K31_MM_GATE_LATE needs K31_MM_K2D=1" "$W/g1only.out" \
  && echo "PASS K31_MM_GATE_LATE without K31_MM_K2D: refused before anything starts" || { echo "FAIL g1only (rc $RC): $(tail -2 $W/g1only.out)"; FAIL=1; }
run k2db16 bare K31_MM_K2=1 K31_MM_K2D=1 K31_MM_K2D_BITS=16
[ "$RC" != 0 ] && [ -z "$RUN" ] && echo "PASS K31_MM_K2D_BITS=16: refused before anything starts" || { echo "FAIL k2db16 (rc $RC)"; FAIL=1; }
run nok2 bare K31_MM_K2D=1
[ "$RC" != 0 ] && [ -z "$RUN" ] && grep -q "K31_MM_K2D needs K31_MM_K2=1" "$W/nok2.out" \
  && echo "PASS K31_MM_K2D=1 without K31_MM_K2=1: refused before anything starts" || { echo "FAIL nok2 (rc $RC): $(tail -2 $W/nok2.out)"; FAIL=1; }
run k2bits bare K31_MM_K2=1 K31_MM_K2_BITS=13 K31_MM_K2D=1
[ "$RC" != 0 ] && [ -z "$RUN" ] && grep -q "separate builds" "$W/k2bits.out" \
  && echo "PASS K31_MM_K2D with K31_MM_K2_BITS: refused before anything starts" || { echo "FAIL k2bits (rc $RC): $(tail -2 $W/k2bits.out)"; FAIL=1; }
run bitsonly bare K31_MM_K2=1 K31_MM_K2D_BITS=2
[ "$RC" != 0 ] && [ -z "$RUN" ] && grep -q "K31_MM_K2D_BITS needs K31_MM_K2D=1" "$W/bitsonly.out" \
  && echo "PASS K31_MM_K2D_BITS without K31_MM_K2D: refused before anything starts" || { echo "FAIL bitsonly (rc $RC): $(tail -2 $W/bitsonly.out)"; FAIL=1; }
run nofork nofork K31_MM_K2=1 K31_MM_K2D=1
[ "$RC" != 0 ] && [ -z "$RUN" ] && grep -q "K31_MM_K2 needs MEGAMOE_FORK=1" "$W/nofork.out" \
  && echo "PASS a profile without the fork headers, K31_MM_K2D=1: refused before anything starts" || { echo "FAIL nofork (rc $RC): $(tail -2 $W/nofork.out)"; FAIL=1; }
[ $FAIL = 0 ] && echo "K31SH MM K2D: ALL PASS" || echo "K31SH MM K2D: FAIL"
exit $FAIL
