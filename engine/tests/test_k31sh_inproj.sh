#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: K31_INPROJ_DIR (the KDA input projections' folder,
# docs/inproj-file.md). Unset (since 1.11): inproj/ beside the stripped model (MODEL's parent) when it holds
# manifest.json, as if named; otherwise no /inproj mount, no K31_INPROJ_* setting reaches the engine (the plain cast, as
# 1.10.1) and one line gives the download that fetches the folder; 0 or empty: the plain cast, one line, even with the
# folder there;
# set to a folder with manifest.json (given by its path through a symlink, from config.env or the environment): the
# folder's real path mounted read-only at /inproj, K31_INPROJ_DIR=/inproj and K31_INPROJ_SHA = its manifest's SHA-256
# in the engine's environment, one line naming it; the command line otherwise as without it; a folder without
# manifest.json: refused before anything starts, in plain words. A K31_INPROJ_SHA from the caller never reaches the
# engine on its own. Nothing starts: the stubs log their arguments.
#   engine/tests/test_k31sh_inproj.sh [WORKDIR]     (WORKDIR: an empty folder; default mktemp)
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/repo/tools/runner/universes" "$W/model" "$W/native" "$W/hi2" "$W/draft" "$W/means" "$W/state" \
  "$W/data/k31-inproj-c" "$W/data/empty"
# (a hi2-k2 record store's layout.json and 92 layers of sparse files of their real sizes: k31.sh's store check)
printf '{"format": "hi2-k2", "experts": 896, "record_bytes": 8527872, "lo2_record_bytes": 9289728, "codes_bytes": 8257536}\n' > "$W/hi2/layout.json"
for L in $(seq -w 1 92); do truncate -s $((896 * 8527872)) "$W/hi2/L$L.hi2"; truncate -s $((896 * 9289728)) "$W/hi2/L$L.lo2"; done
printf '{\n "media_proc_cfg": {"in_patch_limit": 65536, "patch_size": 14, "merge_kernel_size": 2}\n}\n' > "$W/model/preprocessor_config.json"
printf '{"format": "k31-inproj-v1", "layers": {}}\n' > "$W/data/k31-inproj-c/manifest.json"
ln -sfn "$W/data/k31-inproj-c" "$W/inproj-link"
SHA=$(sha256sum "$W/data/k31-inproj-c/manifest.json" | cut -d' ' -f1)
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$SRC/engine/overlay" "$W/repo/engine/"
mkdir -p "$W/repo/engine/k31_engine"; cp "$SRC/engine/k31_engine/storefiles.py" "$W/repo/engine/k31_engine/"
CFG="NATIVE=$W/native
MODEL=$W/model
HI2_DIR=$W/hi2
K31_EXACT_SRC=store
DRAFT=$W/draft
MEANS_DIR=$W/means
STATE=$W/state
KLD_DIR=$W/state/kl
PORT=8199
KDA_RECOVER=0"
echo "$CFG" > "$W/repo/config.env"
cat > "$W/bin/docker" <<'EOS'
#!/bin/bash
echo "docker $*" >> "$STUB_LOG"
if [ "$1" = run ]; then
  case "$*" in *band.sidecar*) k=band;; *) k=engine;; esac
  echo "env $k DIR=${K31_INPROJ_DIR:-} SHA=${K31_INPROJ_SHA:-}" >> "$STUB_LOG"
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
printf 'MemTotal:       %d kB\nMemFree:        1000 kB\nMemAvailable:   %d kB\n' $((494 << 20)) $((100 << 20)) > "$W/meminfo"
FAIL=0
run() { local case=$1; shift; export STUB_LOG=$W/$case.log; : > "$STUB_LOG"
  OUT=$(env -i HOME="$HOME" PATH="$W/bin:/usr/bin:/bin" STUB_LOG="$STUB_LOG" MEMINFO="$W/meminfo" "$@" bash "$W/repo/engine/k31.sh" up default 2>&1); RC=$?
  RUN=$(grep '^docker run ' "$STUB_LOG" | grep -v -- '-m band.sidecar' || true); echo "$OUT" > "$W/$case.out"
  ENG=$(grep '^env engine ' "$STUB_LOG" | tail -1); }
has() { case "$RUN" in *"$1"*) return 0;; esac; return 1; }
said() { case "$OUT" in *"$1"*) return 0;; esac; return 1; }
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }
strip() { echo "$1" | sed "s# -v $W/data/k31-inproj-c:/inproj:ro # #; s# -e K31_INPROJ_DIR # #; s# -e K31_INPROJ_SHA # #" | tr ' ' '\n' | grep -v '^$' | sort; }

run off
OFF=$RUN
{ [ "$RC" = 0 ] && [ -n "$RUN" ] && ! has "/inproj" && ! has "K31_INPROJ" && [ "$ENG" = "env engine DIR= SHA=" ] \
  && said "the KDA input projections: the plain cast, as in 1.10.1 (no inproj/ beside the stripped model, at $W/inproj)" \
  && said "hf download chronarion/Kimi-K3.1-Pro-derpk31pro --include \"inproj/*\" --local-dir $W"; } \
  && pass "unset, no inproj/ beside the stripped model: no mount, no K31_INPROJ_* setting (the plain cast), one line with the download" \
  || fail "off (rc $RC): $ENG $(echo "$OUT" | grep -i 'input proj' | tr '\n' ' ')"
[ "$(echo "$OUT" | grep -c 'KDA input projections')" = 1 ] && pass "  one line" || fail "off: $(echo "$OUT" | grep -c 'KDA input projections') lines"
mkdir -p "$W/inproj"; cp "$W/data/k31-inproj-c/manifest.json" "$W/inproj/"
SHAD=$(sha256sum "$W/inproj/manifest.json" | cut -d' ' -f1)
run default
{ [ "$RC" = 0 ] && has "-v $W/inproj:/inproj:ro " && [ "$ENG" = "env engine DIR=/inproj SHA=$SHAD" ] \
  && said "the KDA input projections from $W/inproj (manifest ${SHAD:0:16}"; } \
  && pass "unset, inproj/ beside the stripped model: taken by default (mounted, its manifest's SHA-256, one line)" \
  || fail "default (rc $RC): $ENG $(echo "$OUT" | grep -i 'input proj' | tr '\n' ' ')"
run zero K31_INPROJ_DIR=0
{ [ "$RC" = 0 ] && ! has "/inproj" && [ "$ENG" = "env engine DIR= SHA=" ] \
  && said "the KDA input projections: the plain cast (K31_INPROJ_DIR off)"; } \
  && pass "K31_INPROJ_DIR=0 with the folder there: the plain cast, one line" || fail "zero (rc $RC): $ENG"
run blank K31_INPROJ_DIR=
{ [ "$RC" = 0 ] && ! has "/inproj" && [ "$ENG" = "env engine DIR= SHA=" ]; } \
  && pass "K31_INPROJ_DIR= (empty) with the folder there: the plain cast" || fail "blank (rc $RC): $ENG"
rm -rf "$W/inproj"
run sha K31_INPROJ_SHA=0123
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine DIR= SHA=" ] && ! has "K31_INPROJ"; } \
  && pass "unset, with a K31_INPROJ_SHA from the caller: it does not reach the engine" || fail "sha (rc $RC): $ENG"
run on K31_INPROJ_DIR="$W/inproj-link"
{ [ "$RC" = 0 ] && has "-v $W/data/k31-inproj-c:/inproj:ro " && has "-e K31_INPROJ_DIR " && has "-e K31_INPROJ_SHA " \
  && [ "$ENG" = "env engine DIR=/inproj SHA=$SHA" ] \
  && said "the KDA input projections from $W/data/k31-inproj-c (manifest ${SHA:0:16}; the engine checks every file as it loads)"; } \
  && pass "set (through a symlink): its real path mounted at /inproj, K31_INPROJ_DIR=/inproj and the manifest's SHA-256, one line" \
  || fail "on (rc $RC): $ENG $(echo "$OUT" | grep -i inproj | tr '\n' ' ')"
[ "$(strip "$OFF")" = "$(strip "$RUN")" ] && pass "  the command line otherwise as without it" \
  || fail "on/off other differences: $(diff <(strip "$OFF") <(strip "$RUN") | head -6 | tr '\n' ' ')"
echo "$CFG
K31_INPROJ_DIR=$W/data/k31-inproj-c" > "$W/repo/config.env"
run cfg
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine DIR=/inproj SHA=$SHA" ] && has "-v $W/data/k31-inproj-c:/inproj:ro "; } \
  && pass "set in config.env: the same" || fail "cfg (rc $RC): $ENG"
run envwins K31_INPROJ_DIR=
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine DIR= SHA=" ] && ! has "/inproj"; } \
  && pass "config.env's folder, K31_INPROJ_DIR= (empty) in the environment: the environment wins, the plain cast" \
  || fail "envwins (rc $RC): $ENG"
echo "$CFG" > "$W/repo/config.env"
run empty K31_INPROJ_DIR="$W/data/empty"
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "K31_INPROJ_DIR=$W/data/empty: no manifest.json there" \
  && said "or set K31_INPROJ_DIR=0 for the plain cast"; } \
  && pass "a folder without manifest.json: refused before anything starts, in plain words" || fail "empty (rc $RC): $(echo "$OUT" | tail -1)"
run nowhere K31_INPROJ_DIR="$W/data/nowhere"
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "no manifest.json there"; } \
  && pass "no such folder: refused before anything starts" || fail "nowhere (rc $RC): $(echo "$OUT" | tail -1)"
[ $FAIL = 0 ] && echo "K31SH INPROJ: ALL PASS" || echo "K31SH INPROJ: SOME FAILED"
exit $FAIL
