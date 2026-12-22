#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed (1.5, K: K31_MM_ALLT / K31_MM_FEW_COMBINE): which fork headers
# `up` mounts. Without the flags overlay/megamoe_k31's two headers (v1.4's); with either flag the K build's
# (overlay/megamoe_k31_k), the only other difference in the command line being the flags themselves; with a flag and a
# profile without the fork headers, a refusal before anything starts. Nothing starts: the stubs log their arguments;
# k31.sh runs from a copy of the engine's k31.sh and profiles with its own config.env under WORKDIR.
#   engine/tests/test_k31sh_k.sh [WORKDIR]     (WORKDIR: an empty folder; default mktemp)
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/repo/tools/runner/universes" "$W/model" "$W/native" "$W/hi2" "$W/draft" "$W/means" "$W/state"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$W/repo/engine/"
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
echo "GPU-84b21d5a-e28c-3068-93f1-5ca038d90ded, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
echo "GPU-73779fc7-ce41-b87b-5239-16e36ce490fe, NVIDIA GB300"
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
  && has "overlay/megamoe_k31/include/deep_gemm/scheduler/mega_moe.cuh:$P/scheduler/mega_moe.cuh:ro" && ! has megamoe_k31_k \
  && echo "PASS fast without the flags: overlay/megamoe_k31's two headers (v1.4's)" || { echo "FAIL plain (rc $RC): $RUN"; FAIL=1; }
PLAIN=$RUN
for f in "K31_MM_ALLT=1" "K31_MM_FEW_COMBINE=1" "K31_MM_ALLT=1 K31_MM_FEW_COMBINE=1"; do
  run k bare $f
  [ "$RC" = 0 ] && has "overlay/megamoe_k31_k/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_situ.cuh:$P/impls/sm100_fp8_fp4_mega_moe_situ.cuh:ro" \
    && has "overlay/megamoe_k31_k/include/deep_gemm/scheduler/mega_moe.cuh:$P/scheduler/mega_moe.cuh:ro" \
    && echo "PASS fast with $f: the K build's two headers" || { echo "FAIL k $f (rc $RC): $RUN"; FAIL=1; }
  a=$(echo "$PLAIN" | tr ' ' '\n' | grep -v '^$' | sort)
  b=$(echo "$RUN" | sed 's#megamoe_k31_k/#megamoe_k31/#g; s/ -e K31_MM_ALLT / /; s/ -e K31_MM_FEW_COMBINE / /' | tr ' ' '\n' | grep -v '^$' | sort)
  [ "$a" = "$b" ] && echo "PASS   ($f) the two command lines differ only by the headers' folder and the flags" \
    || { echo "FAIL ($f) other differences: $(diff <(echo "$a") <(echo "$b") | head -6 | tr '\n' ' ')"; FAIL=1; }
done
run k0 bare K31_MM_ALLT=0 K31_MM_FEW_COMBINE=0
[ "$RC" = 0 ] && ! has megamoe_k31_k && has "overlay/megamoe_k31/include" \
  && echo "PASS fast with both flags 0: v1.4's headers" || { echo "FAIL k0 (rc $RC)"; FAIL=1; }
run nofork nofork K31_MM_ALLT=1
[ "$RC" != 0 ] && [ -z "$RUN" ] && grep -q "need MEGAMOE_FORK=1" "$W/nofork.out" \
  && echo "PASS a profile without the fork headers, K31_MM_ALLT=1: refused before anything starts" || { echo "FAIL nofork (rc $RC): $(tail -2 $W/nofork.out)"; FAIL=1; }
run nofork0 nofork
[ "$RC" = 0 ] && [ -n "$RUN" ] && ! has megamoe_k31 && echo "PASS the same profile without the flags: no fork headers mounted (as before)" || { echo "FAIL nofork0 (rc $RC)"; FAIL=1; }
[ $FAIL = 0 ] && echo "K31SH K: ALL PASS" || echo "K31SH K: FAIL"
exit $FAIL
