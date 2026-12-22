#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed (K2, from DerpK31Duo: K31_MM_K2 / K31_MM_K2_BITS): which
# fork headers `up` mounts. Without the flag overlay/megamoe_k31's two headers; with K31_MM_K2=1 the K2 build's
# (overlay/megamoe_k31_k2), the only other difference in the command line being the flag itself; with
# K31_MM_K2_BITS=N a copy in the state folder whose kernel header is the K2 one with "#define DRP_K2 N" in front;
# with a profile without the fork headers, with the K build or with bits out of range, a refusal before anything
# starts. Nothing starts: the stubs log their arguments; k31.sh runs from a copy under WORKDIR.
#   engine/tests/test_k31sh_mm_k2.sh [WORKDIR]     (WORKDIR: an empty folder; default mktemp)
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/repo/tools/runner/universes" "$W/model" "$W/native" "$W/hi2" "$W/draft" "$W/means" "$W/state"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$W/repo/engine/"
mkdir -p "$W/repo/engine/overlay"; cp -r "$SRC/engine/overlay/megamoe_k31_k2" "$W/repo/engine/overlay/"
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
run plain bare
[ "$RC" = 0 ] && has "overlay/megamoe_k31/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_situ.cuh:$P/impls/sm100_fp8_fp4_mega_moe_situ.cuh:ro" \
  && ! has megamoe_k31_k2 && ! has megamoe_k2_b && echo "PASS fast without K31_MM_K2: overlay/megamoe_k31's two headers" \
  || { echo "FAIL plain (rc $RC): $RUN"; FAIL=1; }
PLAIN=$RUN
run k2 bare K31_MM_K2=1
[ "$RC" = 0 ] && has "overlay/megamoe_k31_k2/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_situ.cuh:$P/impls/sm100_fp8_fp4_mega_moe_situ.cuh:ro" \
  && has "overlay/megamoe_k31_k2/include/deep_gemm/scheduler/mega_moe.cuh:$P/scheduler/mega_moe.cuh:ro" \
  && echo "PASS fast with K31_MM_K2=1: the K2 build's two headers" || { echo "FAIL k2 (rc $RC): $RUN"; FAIL=1; }
a=$(echo "$PLAIN" | tr ' ' '\n' | grep -v '^$' | sort)
b=$(echo "$RUN" | sed 's#megamoe_k31_k2/#megamoe_k31/#g; s/ -e K31_MM_K2 / /' | tr ' ' '\n' | grep -v '^$' | sort)
[ "$a" = "$b" ] && echo "PASS   the two command lines differ only by the headers' folder and the flag" \
  || { echo "FAIL other differences: $(diff <(echo "$a") <(echo "$b") | head -6 | tr '\n' ' ')"; FAIL=1; }
run k2b15 bare K31_MM_K2=1 K31_MM_K2_BITS=15
H=$W/state/megamoe_k2_b15
[ "$RC" = 0 ] && has "$H/impls/sm100_fp8_fp4_mega_moe_situ.cuh:$P/impls/sm100_fp8_fp4_mega_moe_situ.cuh:ro" \
  && has "$H/scheduler/mega_moe.cuh:$P/scheduler/mega_moe.cuh:ro" \
  && [ "$(head -1 $H/impls/sm100_fp8_fp4_mega_moe_situ.cuh)" = "#define DRP_K2 15" ] \
  && cmp -s <(tail -n +2 $H/impls/sm100_fp8_fp4_mega_moe_situ.cuh) "$SRC/engine/overlay/megamoe_k31_k2/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_situ.cuh" \
  && cmp -s $H/scheduler/mega_moe.cuh "$SRC/engine/overlay/megamoe_k31_k2/include/deep_gemm/scheduler/mega_moe.cuh" \
  && echo "PASS K31_MM_K2_BITS=15: the K2 headers with #define DRP_K2 15 in front, from the state folder" \
  || { echo "FAIL k2b15 (rc $RC): $RUN"; FAIL=1; }
run k2b16 bare K31_MM_K2=1 K31_MM_K2_BITS=16
[ "$RC" != 0 ] && [ -z "$RUN" ] && echo "PASS K31_MM_K2_BITS=16: refused before anything starts" || { echo "FAIL k2b16 (rc $RC)"; FAIL=1; }
run k2k bare K31_MM_K2=1 K31_MM_ALLT=1
[ "$RC" != 0 ] && [ -z "$RUN" ] && grep -q "separate builds" "$W/k2k.out" \
  && echo "PASS K31_MM_K2 with the K build: refused before anything starts" || { echo "FAIL k2k (rc $RC): $(tail -2 $W/k2k.out)"; FAIL=1; }
run nofork nofork K31_MM_K2=1
[ "$RC" != 0 ] && [ -z "$RUN" ] && grep -q "K31_MM_K2 needs MEGAMOE_FORK=1" "$W/nofork.out" \
  && echo "PASS a profile without the fork headers, K31_MM_K2=1: refused before anything starts" || { echo "FAIL nofork (rc $RC): $(tail -2 $W/nofork.out)"; FAIL=1; }
[ $FAIL = 0 ] && echo "K31SH MM K2: ALL PASS" || echo "K31SH MM K2: FAIL"
exit $FAIL
