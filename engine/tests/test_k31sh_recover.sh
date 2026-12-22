#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: RecoverSSM (KDA_RECOVER, since 1.7 on by default).
# Unset: on whenever the profile has drafts (every shipped profile): vllm serve gets --use-replayssm and nothing else
# changes; one line says a running conversation keeps 1 saved state; before "ready" two requests are sent (one
# decoding, a ~600-token prompt beside it) and a failed one stops the start. Without drafts it is off with one plain
# line and the server starts. 0 or empty: off, the docker commands byte for byte those of release 1.6's k31.sh (when
# git can show it) and no request before "ready". 1 without drafts, or a value other than 0 / 1: refused with a plain
# line before anything runs. The setting comes from config.env or the environment (the environment wins). Nothing
# starts: the stubs log their arguments.
#   engine/tests/test_k31sh_recover.sh [WORKDIR]     (WORKDIR: an empty folder; default mktemp)
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/repo/tools/runner/universes" "$W/model" "$W/native" "$W/hi2" "$W/draft" "$W/means" "$W/state"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$SRC/engine/overlay" "$W/repo/engine/"
printf 'export K31_MODE=staged\n' > "$W/repo/engine/profiles/nodrafts.env"      # (a profile without drafts)
config() { cat > "$W/$1/config.env" <<EOC
NATIVE=$W/native
MODEL=$W/model
HI2_DIR=$W/hi2
DRAFT=$W/draft
MEANS_DIR=$W/means
STATE=$W/state
KLD_DIR=$W/state/kl
PORT=8199
KV_HOST_GB=0
${2:-}
EOC
}
config repo
cat > "$W/bin/docker" <<'EOS'
#!/bin/bash
echo "docker $*" >> "$STUB_LOG"
case "$1" in run) echo fake-id;; inspect) if [ "${2:-}" = -f ]; then echo running; else exit 1; fi;;
  logs) echo "(EngineCore pid=1) INFO 12-08 09:00:00 [kda.py:780] Using the Triton KDA RecoverSSM verify and commit: the CuTe kernels cannot run"
        echo "(EngineCore pid=1) INFO 12-08 09:00:01 [recoverssm.py:600] Allocated the KDA RecoverSSM verify records: 0.13 GiB";; esac
exit 0
EOS
cat > "$W/bin/curl" <<'EOS'
#!/bin/bash
case "$*" in
  *http_code*) printf 200 ;;
  *chat/completions*) d=""; while [ $# -gt 0 ]; do [ "$1" = -d ] && d=$2; shift; done
    echo "$d" >> "$STUB_LOG.chat"
    if [ "${CURL_FAIL_CHAT:-0}" = 1 ]; then echo '{"error":{"message":"stub failure"}}'
    else echo '{"choices":[{"index":0,"finish_reason":"length","message":{"content":"1 2 3"}}],"usage":{"completion_tokens":3}}'; fi ;;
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
run() { local case=$1 tree=$2 prof=$3; shift 3; export STUB_LOG=$W/$case.log; : > "$STUB_LOG"; rm -f "$STUB_LOG.chat"
  OUT=$(env -i HOME="$HOME" PATH="$W/bin:/usr/bin:/bin" STUB_LOG="$STUB_LOG" MEMINFO="$W/meminfo" WARM_LENGTHS=0 "$@" bash "$W/$tree/engine/k31.sh" up "$prof" 2>&1); RC=$?
  RUN=$(grep '^docker run ' "$STUB_LOG" || true); CHAT=$(cat "$STUB_LOG.chat" 2>/dev/null || true); echo "$OUT" > "$W/$case.out"; }
has() { case "$RUN" in *"$1"*) return 0;; esac; return 1; }
said() { case "$OUT" in *"$1"*) return 0;; esac; return 1; }
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }

run off repo fast KDA_RECOVER=0
OFF=$RUN
{ [ "$RC" = 0 ] && [ -n "$OFF" ] && ! has use-replayssm && [ -z "$CHAT" ] && said "RecoverSSM: off (KDA_RECOVER=0)" \
  && said "ready on :8199"; } \
  && pass "fast, KDA_RECOVER=0: no --use-replayssm, no request before ready, one line" \
  || fail "off (rc $RC): $(echo "$OUT" | tail -2 | tr '\n' ' ')"
run empty repo fast KDA_RECOVER=
{ [ "$RC" = 0 ] && [ "$RUN" = "$OFF" ] && [ -z "$CHAT" ]; } && pass "KDA_RECOVER= (empty): the same docker commands as 0" || fail "empty (rc $RC)"
if git -C "$SRC" cat-file -e v1.6:engine/k31.sh 2>/dev/null; then
  mkdir -p "$W/repo16/engine" "$W/repo16/tools/runner/universes"
  git -C "$SRC" show v1.6:engine/k31.sh > "$W/repo16/engine/k31.sh"; cp -r "$SRC/engine/profiles" "$W/repo16/engine/"
  config repo16
  for p in fast default nortx fast-nortx; do
    run b16-$p repo16 $p K31_MM_K2=0; R16=$(echo "$RUN" | sed "s#$W/repo16#TREE#g")
    run b17-$p repo $p KDA_RECOVER=0 K31_MM_K2=0; R17=$(echo "$RUN" | sed "s#$W/repo#TREE#g")
    { [ -n "$R16" ] && [ "$R16" = "$R17" ]; } && pass "profile $p, KDA_RECOVER=0: docker commands byte for byte as release 1.6's k31.sh" \
      || fail "$p: differs from 1.6: $(diff <(echo "$R16" | tr ' ' '\n') <(echo "$R17" | tr ' ' '\n') | head -6 | tr '\n' ' ')"
  done
else
  echo "SKIP the comparison with release 1.6's k31.sh (git cannot show v1.6:engine/k31.sh here)"
fi
run on repo fast
ON=$RUN
n=$(echo "$ON" | grep -o -- "--use-replayssm" | wc -l)
a=$(echo "$OFF" | tr ' ' '\n' | grep -v '^$')
b=$(echo "$ON" | tr ' ' '\n' | grep -v '^$' | grep -vx -- "--use-replayssm")
{ [ "$RC" = 0 ] && [ "$n" = 1 ] && [ "$a" = "$b" ] \
  && said "RecoverSSM: on (a running conversation keeps 1 saved state instead of 5); KDA_RECOVER=0 turns it off"; } \
  && pass "fast, KDA_RECOVER unset: on by default, --use-replayssm once, nothing else changed, one line" \
  || fail "on (rc $RC, flag $n times): $(diff <(echo "$a") <(echo "$b") | head -4 | tr '\n' ' ') $(echo "$OUT" | grep RecoverSSM | tr '\n' ' ')"
nreq=$(echo "$CHAT" | grep -c '"messages"')
{ [ "$nreq" = 2 ] && echo "$CHAT" | grep -q "Count from 1 to 300" && echo "$CHAT" | grep -q "ferries and boats. The harbour" \
  && [ "$(echo "$CHAT" | grep -o 'The harbour log' | wc -l)" -ge 60 ] && said "RecoverSSM: warm-up requests answered in" \
  && said "Using the Triton KDA RecoverSSM verify and commit"; } \
  && pass "  two warm-up requests before ready (a decoding one, a ~600-token prompt beside it); the engine's RecoverSSM lines repeated" \
  || fail "warm-up: $nreq requests; $(echo "$OUT" | grep -iE 'warm|RecoverSSM' | tr '\n' ' ')"
wl=$(echo "$OUT" | grep -n "warm-up requests answered" | cut -d: -f1); rl=$(echo "$OUT" | grep -n "ready on :8199" | cut -d: -f1)
{ [ -n "$wl" ] && [ -n "$rl" ] && [ "$wl" -lt "$rl" ]; } && pass "  the warm-up comes before \"ready\"" || fail "order: warm-up line $wl, ready line $rl"
for p in default nortx fast-nortx quality; do
  run on-$p repo $p
  { [ "$RC" = 0 ] && has "--use-replayssm" && said "RecoverSSM: on"; } && pass "profile $p, KDA_RECOVER unset: on" \
    || fail "on-$p (rc $RC): $(echo "$OUT" | grep RecoverSSM | tr '\n' ' ')"
done
run one repo fast KDA_RECOVER=1
{ [ "$RC" = 0 ] && [ "$RUN" = "$ON" ] && said "RecoverSSM: on (KDA_RECOVER=1"; } && pass "KDA_RECOVER=1: the same docker commands as unset" \
  || fail "one (rc $RC)"
run onfail repo fast CURL_FAIL_CHAT=1
{ [ "$RC" != 0 ] && said "the warm-up requests failed" && ! said "ready on :8199"; } \
  && pass "a failed warm-up request stops the start (rc $RC), plain line, no \"ready\"" || fail "warm-up failure (rc $RC): $(echo "$OUT" | tail -2 | tr '\n' ' ')"
run nodrafts repo nodrafts
{ [ "$RC" = 0 ] && ! has use-replayssm && [ -z "$CHAT" ] && said "RecoverSSM: off: this profile runs without drafts" \
  && said "ready on :8199"; } \
  && pass "a profile without drafts, KDA_RECOVER unset: off with one plain line, and the server starts" \
  || fail "nodrafts (rc $RC): $(echo "$OUT" | tail -2 | tr '\n' ' ')"
run emptydrafts repo fast DRAFTS=
{ [ "$RC" = 0 ] && ! has use-replayssm && said "RecoverSSM: off: this profile runs without drafts"; } \
  && pass "fast with DRAFTS= (empty) from the environment: off with one plain line, and the server starts" \
  || fail "emptydrafts (rc $RC): $(echo "$OUT" | tail -2 | tr '\n' ' ')"
run onenodrafts repo nodrafts KDA_RECOVER=1
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && [ -z "$CHAT" ] && said "KDA_RECOVER=1 needs drafts"; } \
  && pass "KDA_RECOVER=1 without drafts: refused before anything starts (an explicit request that cannot be met)" \
  || fail "onenodrafts (rc $RC): $(echo "$OUT" | tail -2 | tr '\n' ' ')"
run words repo fast KDA_RECOVER=yes
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "KDA_RECOVER=yes: 0 turns"; } \
  && pass "KDA_RECOVER=yes: refused with a plain line" || fail "words (rc $RC): $(echo "$OUT" | tail -1)"
config repo "KDA_RECOVER=0"
run cfg repo fast
{ [ "$RC" = 0 ] && [ "$RUN" = "$OFF" ]; } && pass "KDA_RECOVER=0 in config.env: off" || fail "config (rc $RC)"
run cfgenv repo fast KDA_RECOVER=1
{ [ "$RC" = 0 ] && has "--use-replayssm"; } && pass "config.env 0, environment 1: on (the environment wins)" || fail "config + env (rc $RC)"
config repo
[ $FAIL = 0 ] && echo "K31SH RECOVER: ALL PASS" || echo "K31SH RECOVER: FAILED"
exit $FAIL
