#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: images (VISION). Unset or 0: the docker commands are byte for
# byte those of the k31.sh in git's HEAD (text only: --language-model-only). VISION=1: no --language-model-only, the
# images a request (VISION_IMAGES, default 8) as --limit-mm-per-prompt, VISION_GB (default 2) GiB taken from KV_BYTES
# and MAXLEN shrunk to what the rest holds (16 GiB: 262,144 tokens) in whole 16,384-token blocks, one plain line;
# VISION_PATCHES: the checkpoint's preprocessor_config.json with in_patch_limit changed (everything else kept), mounted
# over the checkpoint's own. Other values of VISION, VISION_GB, VISION_IMAGES or VISION_PATCHES, or a VISION_GB that
# leaves under 4 GiB of keys and values: refused before anything starts. With images on, three warm-up requests before
# "ready" (one image, two, one of 4000x3000; a failed one stops the start). Nothing starts: the stubs log their arguments.
#   engine/tests/test_k31sh_vision.sh [WORKDIR]       (K31SH_BASE=REV: compare with that revision's k31.sh, default HEAD)
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/repo/tools/runner/universes" "$W/model" "$W/draft" "$W/means" "$W/state"
printf '{\n "media_proc_cfg": {"in_patch_limit": 65536, "patch_size": 14, "merge_kernel_size": 2},\n "auto_map": {"AutoProcessor": "x"}\n}\n' > "$W/model/preprocessor_config.json"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$SRC/engine/overlay" "$W/repo/engine/"
mkdir -p "$W/repo/engine/k31_engine"; cp "$SRC/engine/k31_engine/storefiles.py" "$W/repo/engine/k31_engine/"
store() {   # a hi2-k2 record store's layout.json and 92 layers of sparse files, real sizes (no disk space)
  local d=$1 L; mkdir -p "$d"
  printf '{"format": "hi2-k2", "experts": 896, "record_bytes": 8527872, "lo2_record_bytes": 9289728, "codes_bytes": 8257536}\n' > "$d/layout.json"
  for L in $(seq -w 1 92); do truncate -s $((896 * 8527872)) "$d/L$L.hi2"; truncate -s $((896 * 9289728)) "$d/L$L.lo2"; done
}
store "$W/hi2"
config() { { echo "MODEL=$W/model"; echo "HI2_DIR=$W/hi2"; echo "DRAFT=$W/draft"; echo "MEANS_DIR=$W/means"
             echo "STATE=$W/state"; echo "KLD_DIR=$W/state/kl"; echo "PORT=8199"; echo "KV_HOST_GB=0"; echo "KDA_RECOVER=0"; } > "$W/$1/config.env"; }
cat > "$W/bin/docker" <<'EOS'
#!/bin/bash
echo "docker $*" >> "$STUB_LOG"
case "$1" in run) echo fake-id;; inspect) if [ "${2:-}" = -f ]; then echo running; else exit 1; fi;; esac
exit 0
EOS
cat > "$W/bin/curl" <<'EOS'
#!/bin/bash
echo "curl $*" >> "$STUB_LOG"
case "$*" in
  *http_code*) printf 200 ;;
  *chat/completions*) if [ "${STUB_CHAT:-ok}" = ok ]; then
                        echo '{"choices": [{"finish_reason": "length"}], "usage": {"prompt_tokens": 300, "completion_tokens": 2}}'
                      else echo '{}'; fi ;;
  *) echo "{}" ;;
esac
EOS
cat > "$W/bin/nvidia-smi" <<'EOS'
#!/bin/bash
echo "GPU-00000000-0000-0000-0000-000000000060, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
echo "GPU-00000000-0000-0000-0000-0000000000b3, NVIDIA GB300"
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

config repo
BASE=${K31SH_BASE:-HEAD}
if git -C "$SRC" cat-file -e "$BASE:engine/k31.sh" 2>/dev/null; then
  mkdir -p "$W/head/engine" "$W/head/tools/runner/universes"
  git -C "$SRC" show "$BASE:engine/k31.sh" > "$W/head/engine/k31.sh"; cp -r "$SRC/engine/profiles" "$SRC/engine/overlay" "$W/head/engine/"
  mkdir -p "$W/head/engine/k31_engine"; cp "$SRC/engine/k31_engine/storefiles.py" "$W/head/engine/k31_engine/"
  config head
  for p in fast default; do
    run h-$p head $p K31_MM_K2=0; A=$(echo "$RUN" | sed "s#$W/head#TREE#g")
    run n-$p repo $p K31_MM_K2=0; B=$(echo "$RUN" | sed "s#$W/repo#TREE#g")
    run z-$p repo $p K31_MM_K2=0 VISION=0; C=$(echo "$RUN" | sed "s#$W/repo#TREE#g")
    { [ -n "$A" ] && [ "$A" = "$B" ] && [ "$A" = "$C" ]; } \
      && pass "profile $p, VISION unset and VISION=0: docker commands byte for byte those of $BASE's k31.sh" \
      || fail "$p differs: $(diff <(echo "$A" | tr ' ' '\n') <(echo "$B" | tr ' ' '\n') | head -6 | tr '\n' ' ')"
  done
else
  echo "SKIP the comparison with git's HEAD (no git here)"
fi
run off repo fast
{ [ "$RC" = 0 ] && has "--language-model-only" && ! has "--limit-mm-per-prompt" && has "--kv-cache-memory-bytes 17179869184" \
  && has "--max-model-len 262144" && ! has "--quantization-config" && ! said "images on"; } \
  && pass "text only by default: --language-model-only, the profile's KV and MAXLEN, no quantization config" \
  || fail "off (rc $RC)"
! grep -q 'chat/completions' "$STUB_LOG" && pass "text only: no warm-up requests with images" || fail "off: requests sent"
run on repo fast VISION=1
{ [ "$RC" = 0 ] && ! has "--language-model-only" && has '--limit-mm-per-prompt {"image":8}' \
  && has "--kv-cache-memory-bytes 15032385536" && has "--max-model-len 229376" && ! has preprocessor_config \
  && has '--quantization-config {"ignore":["vision_tower.*","mm_projector.*"]}' \
  && said "images on (VISION=1): up to 8 a request; 2 GiB"; } \
  && pass "VISION=1: no --language-model-only, 8 images a request, 2 GiB from the keys and values (16 -> 14 GiB), MAXLEN 262,144 -> 229,376, the vision tower and projector left out of the FP8 quantization, one line" \
  || fail "on (rc $RC): $(echo "$OUT" | grep -i image | head -2 | tr '\n' ' ')"
# the warm-up: three requests before "ready", in this order, each a valid PNG of the size named
{ [ "$(grep 'chat/completions' "$STUB_LOG" | grep -oE 'warmup/[a-z]+\.json' | tr '\n' ' ')" = "warmup/one.json warmup/two.json warmup/large.json " ] \
  && said "images: warm-up requests answered in" && python3 -I - "$W/state/vision/warmup" <<'EOS'
import base64, json, struct, sys, zlib
def sizes(name):
    d = json.load(open(f"{sys.argv[1]}/{name}.json"))
    assert d["max_tokens"] == 2 and d["messages"][0]["role"] == "user"
    out = []
    for part in d["messages"][0]["content"]:
        if part["type"] != "image_url":
            continue
        b = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
        assert b[:8] == b"\x89PNG\r\n\x1a\n"
        i, idat, wh = 8, b"", None
        while i < len(b):
            n, = struct.unpack(">I", b[i:i + 4]); t = b[i + 4:i + 8]; c = b[i + 8:i + 8 + n]
            assert struct.unpack(">I", b[i + 8 + n:i + 12 + n])[0] == zlib.crc32(t + c)
            if t == b"IHDR":
                wh = struct.unpack(">II", c[:8]); assert c[8:10] == b"\x08\x02"
            if t == b"IDAT":
                idat += c
            i += 12 + n
        assert len(zlib.decompress(idat)) == wh[1] * (1 + 3 * wh[0])
        out.append(wh)
    return out
assert sizes("one") == [(448, 448)] and sizes("two") == [(448, 448), (320, 240)] and sizes("large") == [(4000, 3000)]
EOS
} && pass "VISION=1: three warm-up requests before ready (one image of 448x448, two, one of 4000x3000; valid PNGs), one line" \
  || fail "warm-up: $(grep 'chat/completions' "$STUB_LOG" | wc -l) requests; $(echo "$OUT" | grep -i 'warm-up' | head -1)"
run warm1 repo fast VISION=1 VISION_IMAGES=1
{ [ "$RC" = 0 ] && [ "$(grep 'chat/completions' "$STUB_LOG" | grep -oE 'warmup/[a-z]+\.json' | tr '\n' ' ')" = "warmup/one.json warmup/large.json " ]; } \
  && pass "VISION_IMAGES=1: the warm-up leaves out the request with two images" || fail "warm1 (rc $RC)"
run warmbad repo fast VISION=1 STUB_CHAT=bad
{ [ "$RC" != 0 ] && said "images: the warm-up request (one) failed"; } \
  && pass "a warm-up request without an answer stops the start ($(echo "$OUT" | grep -o 'images: the warm-up.*' | cut -c1-80))" \
  || fail "warmbad (rc $RC)"
run big repo fast VISION=1 KV_BYTES=23622320128
{ [ "$RC" = 0 ] && has "--kv-cache-memory-bytes 21474836480" && has "--max-model-len 262144"; } \
  && pass "VISION=1 with 22 GiB of keys and values: 20 GiB left, MAXLEN kept" || fail "big (rc $RC)"
run opts repo fast VISION=1 VISION_GB=3 VISION_IMAGES=2 VISION_PATCHES=16384
P=$W/state/vision/preprocessor_config.json
{ [ "$RC" = 0 ] && has '--limit-mm-per-prompt {"image":2}' && has "--kv-cache-memory-bytes 13958643712" \
  && has "--max-model-len 212992" && has "-v $P:/model/preprocessor_config.json:ro" \
  && python3 -I -c 'import json, sys; c = json.load(open(sys.argv[1])); m = c["media_proc_cfg"]
sys.exit(0 if m["in_patch_limit"] == 16384 and m["patch_size"] == 14 and c["auto_map"] == {"AutoProcessor": "x"} else 1)' "$P"; } \
  && pass "VISION_GB=3, VISION_IMAGES=2, VISION_PATCHES=16384: their flags, the patch limit in a copy of the checkpoint's settings mounted over them" \
  || fail "opts (rc $RC)"
run qc repo fast VISION=1 'QUANT_CONFIG={"ignore":["lm_head"]}'
{ [ "$RC" = 0 ] && has '--quantization-config {"ignore":["lm_head","vision_tower.*","mm_projector.*"]}'; } \
  && pass "VISION=1 with a QUANT_CONFIG of its own: the two vision patterns added to its ignore list" || fail "qc (rc $RC)"
for bad in "VISION=2" "VISION=1 VISION_GB=x" "VISION=1 VISION_IMAGES=0" "VISION=1 VISION_PATCHES=lots" "VISION=1 VISION_GB=13"; do
  run bad repo fast $bad
  { [ "$RC" != 0 ] && [ -z "$RUN" ]; } && pass "$bad: refused before anything starts ($(echo "$OUT" | tail -1 | cut -c1-90))" \
    || fail "$bad (rc $RC)"
done
[ $FAIL = 0 ] && echo "K31SH VISION: ALL PASS" || echo "K31SH VISION: FAILED"
exit $FAIL
