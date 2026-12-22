#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: the warm-up over prompt lengths (since 2.0, WARM_LENGTHS). By default, after
# the RecoverSSM requests and before "ready", one prompt of each size from about 100 to 16,300 tokens (the experts' kernels are compiled
# for each size of call), each a file of its own text, no file left behind, one line; a slow one (compiling) has a line of its own.
# WARM_LENGTHS=0 or HARNESS=1: none. Sizes that MAXLEN does not allow are left out. A prompt that is not answered is logged and the
# start goes on while the server answers /health; when it does not, the start fails. Nothing starts: the stubs log their arguments.
#   engine/tests/test_k31sh_lengths.sh [WORKDIR]     (WORKDIR: an empty folder; default mktemp)
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/repo/tools/runner/universes" "$W/model" "$W/native" "$W/hi2" "$W/draft" "$W/means" "$W/state"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$SRC/engine/overlay" "$W/repo/engine/"
cat > "$W/repo/config.env" <<EOC
NATIVE=$W/native
MODEL=$W/model
HI2_DIR=$W/hi2
DRAFT=$W/draft
MEANS_DIR=$W/means
STATE=$W/state
KLD_DIR=$W/state/kl
PORT=8199
KV_HOST_GB=0
EOC
cat > "$W/bin/docker" <<'EOS'
#!/bin/bash
case "$1" in run) echo fake-id;; inspect) if [ "${2:-}" = -f ]; then echo running; else exit 1; fi;; esac
exit 0
EOS
# curl: /health answers 200 until a prompt of FAIL_AT tokens was refused with DEAD=1; a chat request's body (inline or @file) goes to the log
cat > "$W/bin/curl" <<'EOS'
#!/bin/bash
case "$*" in
  *http_code*) if [ -e "$STUB_LOG.dead" ]; then printf 000; else printf 200; fi ;;
  *chat/completions*) d=""; while [ $# -gt 0 ]; do [ "$1" = -d ] && d=$2; shift; done
    case "$d" in @*) d=$(cat "${d#@}") ;; esac
    echo "$d" >> "$STUB_LOG.chat"
    case "$d" in *"Page ${FAIL_AT:-none}."*) [ "${DEAD:-0}" = 1 ] && : > "$STUB_LOG.dead"; echo '{"error":{"message":"stub failure"}}'; exit 0 ;; esac
    echo '{"choices":[{"index":0,"finish_reason":"length","message":{"content":"1 2"}}],"usage":{"completion_tokens":2}}' ;;
  *) echo '{"data":[]}' ;;
esac
EOS
cat > "$W/bin/nvidia-smi" <<'EOS'
#!/bin/bash
echo "GPU-84b21d5a-e28c-3068-93f1-5ca038d90ded, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
echo "GPU-73779fc7-ce41-b87b-5239-16e36ce490fe, NVIDIA GB300"
EOS
chmod +x "$W/bin/"*
printf 'MemTotal:       %d kB\nMemFree:        1000 kB\nMemAvailable:   %d kB\n' $((494 << 20)) $((100 << 20)) > "$W/meminfo"
FAIL=0
run() { local case=$1 prof=$2; shift 2; export STUB_LOG=$W/$case.log; : > "$STUB_LOG"; rm -f "$STUB_LOG.chat" "$STUB_LOG.dead"
  OUT=$(env -i HOME="$HOME" PATH="$W/bin:/usr/bin:/bin" STUB_LOG="$STUB_LOG" MEMINFO="$W/meminfo" "$@" bash "$W/repo/engine/k31.sh" up "$prof" 2>&1); RC=$?
  PAGES=$(grep -oE '"Page [0-9]+' "$STUB_LOG.chat" 2> /dev/null | grep -oE '[0-9]+' | tr '\n' ' '); echo "$OUT" > "$W/$case.out"; }
said() { case "$OUT" in *"$1"*) return 0;; esac; return 1; }
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }
ALL="100 140 200 270 340 460 600 800 1060 1400 1900 2500 3300 4400 5800 7600 9000 12700 16300 "
for p in default fast nortx; do
  run on-$p $p
  { [ "$RC" = 0 ] && [ "$PAGES" = "$ALL" ] && said "prompt lengths: 19 warm-up prompts read in" && said "ready on :8199"; } \
    && pass "$p: one prompt of each of the 19 sizes" || fail "on-$p (rc $RC): pages $PAGES; $(echo "$OUT" | tail -2 | tr '\n' ' ')"
done
a=$(echo "$OUT" | grep -n "prompt lengths: 19" | cut -d: -f1); b=$(echo "$OUT" | grep -n "ready on :8199" | cut -d: -f1)
c=$(echo "$OUT" | grep -n "RecoverSSM: warm-up requests answered" | cut -d: -f1)
{ [ -n "$a" ] && [ -n "$b" ] && [ -n "$c" ] && [ "$c" -lt "$a" ] && [ "$a" -lt "$b" ]; } && pass "after the RecoverSSM requests, before \"ready\"" \
  || fail "order: RecoverSSM $c, lengths $a, ready $b"
bad=""; for n in $ALL; do
  k=$(grep "\"Page $n\." "$STUB_LOG.chat" | grep -o "The harbour log" | wc -l); [ "$k" = $((n / 10)) ] || bad="$bad $n:$k"; done
{ [ -z "$bad" ] && [ "$(grep -c '"max_tokens": 2,' "$STUB_LOG.chat")" = 19 ] && [ ! -e "$W/state/.warm-length.json" ]; } \
  && pass "each prompt as long as its size says, 2 tokens answered, no file left behind" || fail "the prompts: $bad; $(ls "$W/state/.warm-length.json" 2>&1)"
run off default WARM_LENGTHS=0
{ [ "$RC" = 0 ] && [ -z "$PAGES" ] && ! said "prompt lengths" && said "ready on :8199"; } && pass "WARM_LENGTHS=0: none" || fail "off (rc $RC): $PAGES"
run harness default HARNESS=1
{ [ "$RC" = 0 ] && [ -z "$PAGES" ] && said "ready on :8199"; } && pass "HARNESS=1: none" || fail "harness (rc $RC): $PAGES"
run short default MAXLEN=5000
{ [ "$RC" = 0 ] && [ "$PAGES" = "100 140 200 270 340 460 600 800 1060 1400 1900 2500 3300 4400 " ] && said "prompt lengths: 14 warm-up prompts"; } \
  && pass "MAXLEN=5000: the sizes under it" || fail "short (rc $RC): $PAGES"
run refused default FAIL_AT=600
{ [ "$RC" = 0 ] && [ "$PAGES" = "100 140 200 270 340 460 600 " ] && said "about 600 tokens was not answered" && said "ready on :8199"; } \
  && pass "a prompt not answered: logged, the start goes on" || fail "refused (rc $RC): $PAGES; $(echo "$OUT" | tail -2 | tr '\n' ' ')"
run dead default FAIL_AT=600 DEAD=1
{ [ "$RC" != 0 ] && said "the server no longer answers" && ! said "ready on :8199"; } && pass "the server gone during a prompt: the start fails" \
  || fail "dead (rc $RC): $(echo "$OUT" | tail -2 | tr '\n' ' ')"
[ $FAIL = 0 ] && echo "K31SH LENGTHS: ALL PASS" || echo "K31SH LENGTHS: FAILED"
exit $FAIL
