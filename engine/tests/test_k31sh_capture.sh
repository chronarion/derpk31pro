#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: the largest CUDA graph (since 1.13). vLLM's default is
# max_num_seqs x (1 + drafts) x 2 rows; when that is above K31_DECODE_SPLIT_MAX (40 unless set), k31.sh passes
# --compilation-config '{"max_cudagraph_capture_size":N}' with N = K31_DECODE_SPLIT_MAX and says so in one line; at the
# profiles' 4 conversations and 4 drafts (40) nothing is passed and the command line is as 1.12's. Not with EAGER (no
# graphs). A SERVE_EXTRA flag comes after it (vLLM takes the last; the engine's own check refuses a larger graph). Nothing
# starts: the stubs log their arguments.
#   engine/tests/test_k31sh_capture.sh [WORKDIR]     (WORKDIR: an empty folder; default mktemp)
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
  RUN=$(grep '^docker run ' "$STUB_LOG" | grep -v -- '-m band.sidecar' || true); echo "$OUT" > "$W/$case.out"; }
has() { case "$RUN" in *"$1"*) return 0;; esac; return 1; }
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }
said() { case "$OUT" in *"$1"*) return 0;; esac; return 1; }
CC='--compilation-config {"max_cudagraph_capture_size":'
for p in default fast nortx; do
  run def-$p $p
  { [ "$RC" = 0 ] && [ -n "$RUN" ] && ! has "--compilation-config" && ! said "CUDA graphs up to"; } \
    && pass "$p, 4 conversations at 4 drafts (vLLM's default 40): nothing passed, no line" || fail "$p default (rc $RC)"
done
for p in default fast nortx; do
  run d7-$p $p DRAFTS=7
  { [ "$RC" = 0 ] && has "${CC}40}" && said "CUDA graphs up to 40 rows (vLLM's default here: 64 = 4 conversations x (1 + 7 drafts) x 2"; } \
    && pass "$p, DRAFTS=7 (vLLM's default 64): held at 40, one line" || fail "$p DRAFTS=7 (rc $RC): $(echo "$OUT" | grep -i graphs | tail -1)"
done
run s8 default MAX_SEQS=8
{ [ "$RC" = 0 ] && has "${CC}40}" && said "80 = 8 conversations x (1 + 4 drafts) x 2"; } \
  && pass "MAX_SEQS=8 (vLLM's default 80): held at 40" || fail "s8 (rc $RC)"
run eager default DRAFTS=7 EAGER=1
{ [ "$RC" = 0 ] && ! has "--compilation-config" && has "--enforce-eager"; } \
  && pass "DRAFTS=7 EAGER=1: no graphs, nothing passed" || fail "eager (rc $RC)"
run split32 default K31_DECODE_SPLIT_MAX=32
{ [ "$RC" = 0 ] && has "${CC}32}"; } && pass "K31_DECODE_SPLIT_MAX=32 at 4 drafts (40 > 32): held at 32" || fail "split32 (rc $RC)"
run split64 default K31_DECODE_SPLIT_MAX=64 DRAFTS=7
{ [ "$RC" = 0 ] && has "${CC}47}" && said "below K31_BAND_BULK_MIN"; } \
  && pass "K31_DECODE_SPLIT_MAX=64 DRAFTS=7 with the RTX band: held at 47, below K31_BAND_BULK_MIN (48)" || fail "split64 (rc $RC)"
run split64n nortx K31_DECODE_SPLIT_MAX=64 DRAFTS=7
{ [ "$RC" = 0 ] && ! has "--compilation-config"; } && pass "the same without the RTX (nortx: 64, not above 64): nothing passed" \
  || fail "split64n (rc $RC)"
run extra default DRAFTS=7 SERVE_EXTRA_FLAG=--compilation-config 'SERVE_EXTRA={"max_cudagraph_capture_size":64}'
ours=${RUN%%"${CC}40}"*}; theirs=${RUN%%"${CC}64}"*}
{ [ "$RC" = 0 ] && has "${CC}40}" && has "${CC}64}" && [ ${#ours} -lt ${#theirs} ]; } \
  && pass "DRAFTS=7 with a SERVE_EXTRA --compilation-config: ours first, the given one last (the engine checks what vLLM takes)" \
  || fail "extra (rc $RC)"
[ $FAIL = 0 ] && echo "K31SH CAPTURE: ALL PASS" || echo "K31SH CAPTURE: SOME FAILED"
exit $FAIL
