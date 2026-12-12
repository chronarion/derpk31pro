#!/bin/bash
# derpk31pro: serve Kimi K3.1 Pro on a DGX Station GB300 (+ RTX PRO 6000) with vLLM (kimi-k31 image) and the
# k31_engine MegaMoE hook.
#   k31.sh up [PROFILE]     start (PROFILE = profiles/PROFILE.env, default: default)
#   k31.sh down | status | logs [N]
# Paths and GPUs come from ../config.env (copy config.example.env and edit it) or the environment. The served model is
# a stripped checkpoint (MODEL, no routed experts); the engine reads the 2-bit records from the record store (HI2_DIR,
# store/build_store.py) and the experts in GPU memory from the official checkpoint (NATIVE) or, without it, rebuilds
# them from the record store's hi2 + lo2 records (K31_EXACT_SRC, below).
set -u
D=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$D/.." && pwd)
# Settings passed in the environment win over config.env and the profile (every variable can be overridden from the
# environment): snapshot them before sourcing, re-apply after
_caller=$(export -p | grep -E '^declare -x (K31_[A-Z0-9_]*|DRAFT|DRAFT_FINAL|DRAFTS|DRAFT_REJECT|SPEC_EXTRA|KV_BYTES|MAXLEN|MAX_SEQS|MAX_BATCHED|GPU_UTIL|CPUS|BAND_CPUS|MEM_LIMIT|MEGAMOE_FORK|GEN_DEFAULTS|PREFIX_UNIT|ALLOC_CONF|HI2_DIR|KV_HOST_GB|KDA_RECOVER|VISION|VISION_GB|VISION_IMAGES|VISION_PATCHES)=' || true)
[ -f "$REPO/config.env" ] && . "$REPO/config.env"
PROFILE=${2:-default}
[ -f "$D/profiles/$PROFILE.env" ] && . "$D/profiles/$PROFILE.env"
eval "$_caller"
# K31_POLICY (a container path, /engine/...; from the environment or the profile): its optional "env" object sets global
# knobs that are not set yet (the environment and the profile win)
if [ -n "${K31_POLICY:-}" ] && [ "${1:-}" = up ]; then
  _pf=${K31_POLICY/#\/engine/$D}
  [ -f "$_pf" ] || { echo "K31_POLICY $K31_POLICY: no file $_pf"; exit 1; }
  _pe=$(python3 -I -c 'import json, os, shlex, sys
cfg = json.load(open(sys.argv[1]))
for k, v in cfg.get("env", {}).items():
    if k not in os.environ:
        print(f"export {k}={shlex.quote(str(v))}")' "$_pf") || { echo "K31_POLICY $_pf: unreadable"; exit 1; }
  eval "$_pe"
fi
# K31_LATE=1 (the late tier, k31_engine/latetier.py; off by default) posts its jobs to the Grace pool: it implies
# K31_POOL=1 and the pool's core layout below
case "${K31_LATE:-0}" in ""|0) ;; *) export K31_POOL=1 ;; esac
# K31_POOL=1 (the Grace pool, k31_engine/cpupool.py; off by default): the engine container also holds the pool's
# cores (POOL_CPUS, default 0-71; the pool takes K31_POOL_CORE0.. = 24-71), the engine's own threads move to
# K31_POOL_HOST_CPUS (0-21) and the band sidecar to BAND_CPUS (22-23)
if [ "${K31_POOL:-0}" = 1 ]; then
  CPUS=${POOL_CPUS:-0-71}
  BAND_CPUS=${BAND_CPUS:-22-23}
  export K31_POOL_HOST_CPUS=${K31_POOL_HOST_CPUS:-0-21}
fi
IMG=${IMG:-vllm/vllm-openai:kimi-k31}
MODEL=${MODEL:?set MODEL (the stripped checkpoint, store/run_kstrip.sh) in config.env}
# The experts in GPU memory (since 1.8, k31_engine/exactsrc.py): their exact MXFP4 rows are read from the official
# checkpoint (NATIVE) or rebuilt from the record store's hi2 + lo2 records, the same bits either way. K31_EXACT_SRC
# unset: the checkpoint when NATIVE is set, else the record store. native: the checkpoint (needs NATIVE). store: the
# record store, and NATIVE is neither mounted nor read, so the checkpoint can be deleted once the record store and the
# stripped checkpoint are built (both are built from it) or downloaded. The record store must then be in the format the
# profile asks for (K31_REC_FMT) and hold every layer's hi2 and lo2 files whole (k31_engine/storefiles.py checks
# layout.json and the sizes before anything starts).
NATIVE=${NATIVE:-}
DRAFT=${DRAFT:-}
HI2_DIR=${HI2_DIR:?set HI2_DIR (the record store, store/build_store.py) in config.env}
STATE=${STATE:-$REPO/state}
KLD_DIR=${KLD_DIR:-$STATE/kld}                     # the KLD harness's references and exact-KL outputs (/kl)
MEANS_DIR=${MEANS_DIR:-}                           # the cut picks' mean tables (/means; K31_CUT_MEAN=/means)
RUN_AS=${RUN_AS:-$(id -u):$(id -g)}
gpu_uuid() { nvidia-smi --query-gpu=uuid,name --format=csv,noheader 2>/dev/null | awk -F', ' -v pat="$1" 'index($2, pat) {print $1; exit}'; }
GB=${GB:-$(gpu_uuid GB300)}
[ -n "$GB" ] || { echo "no GB300 found (nvidia-smi); set GB to its UUID"; exit 1; }
PORT=${PORT:-8113}
NAME=${NAME:-derpk31pro}
MAXLEN=${MAXLEN:-65536}
# VISION=1 (off by default, README "Images"): images in prompts. The vision tower and its projector (168 tensors,
# 0.83 GiB, already in the stripped checkpoint) are loaded and vLLM's own image path runs: the API server reads and
# resizes each image, the encoder runs on the GB300 before the step that reads the image's tokens, and every step passes
# the model embeddings instead of token ids. The tower, the encoder's peak and its cache take VISION_GB GiB (default 2;
# measured 1.30 GiB)
# of GPU memory from the keys and values (KV_BYTES; MAXLEN shrinks with it when one request no longer fits: 16 GiB hold
# 262,144 tokens); VISION_IMAGES (default 8) images per request at most; VISION_PATCHES: at most this many 14-pixel
# patches an image (the model's own limit, 65,536: up to 16,384 tokens; larger images are scaled down). Unset or 0:
# --language-model-only, as before.
VISION=${VISION:-0}
VISION_ARGS=()
case "$VISION" in
  0|"") VISION_ARGS=(--language-model-only) ;;
  1)
    VISION_GB=${VISION_GB:-2} VISION_IMAGES=${VISION_IMAGES:-8}
    [[ "$VISION_GB" =~ ^[0-9]+$ ]] && [[ "$VISION_IMAGES" =~ ^[1-9][0-9]*$ ]] \
      || { echo "VISION_GB=$VISION_GB (whole GiB) and VISION_IMAGES=$VISION_IMAGES (1 or more): whole numbers"; exit 1; }
    if [ -n "${KV_BYTES:-}" ]; then
      KV_BYTES=$(( KV_BYTES - (VISION_GB << 30) ))
      [ "$KV_BYTES" -ge $((4 << 30)) ] || { echo "VISION_GB=$VISION_GB leaves $((KV_BYTES >> 20)) MiB of KV_BYTES: too little"; exit 1; }
      _fit=$(( (KV_BYTES >> 20) * 16 / 16384 * 16384 ))
      [ "$MAXLEN" -gt "$_fit" ] && MAXLEN=$_fit
    fi
    VISION_ARGS=(--limit-mm-per-prompt "{\"image\":$VISION_IMAGES}")
    # the vision tower and its projector stay in BF16, as the checkpoint has them: the online FP8 of the other linear
    # layers (QUANT) leaves them out (the projector casts its input to its weights' type, and FP8 kernels take BF16 input)
    QUANT_CONFIG=$(python3 -I -c 'import json, sys
c = json.loads(sys.argv[1] or "{}")
c["ignore"] = list(dict.fromkeys(list(c.get("ignore") or []) + ["vision_tower.*", "mm_projector.*"]))
print(json.dumps(c, separators=(",", ":")))' "${QUANT_CONFIG:-}") || { echo "QUANT_CONFIG=${QUANT_CONFIG:-}: not JSON"; exit 1; }
    if [ -n "${VISION_PATCHES:-}" ]; then
      [[ "$VISION_PATCHES" =~ ^[1-9][0-9]*$ ]] || { echo "VISION_PATCHES=$VISION_PATCHES: a whole number of patches"; exit 1; }
      VISION_PREP=$STATE/vision/preprocessor_config.json   # (the checkpoint's own, with the limit changed; mounted over it)
    fi ;;
  *) echo "VISION=$VISION: 1 (images in prompts) or 0 (text only, the default)"; exit 1 ;;
esac
log() { echo "[k31 $(date +%T)] $*"; }
# KV_HOST_GB (since 1.6 on by default): a second level of the prefix cache in host memory (k31_engine/kvtier.py, vLLM's
# SimpleCPUOffloadConnector). Conversations that GPU memory no longer holds are copied back from it instead of being
# read again from their first token. Unset: sized automatically at start-up, after the model has loaded, to the most
# that leaves 20 GiB of host memory available (K31_KV_HOST_RESERVE_GB) and fits the engine's memory limit, up to 44 GiB
# (K31_KV_HOST_AUTO_GB); under 20 GiB (K31_KV_HOST_MIN_GB) it stays off. The limit (MEM_LIMIT) grows by at most that
# much, and never past the host's memory. KV_HOST_GB=N: exactly N GiB (the start stops with a plain message if it
# does not fit). KV_HOST_GB=0 or empty: off. The store moves blocks of 16,384 tokens (585.7 MiB with the profiles'
# drafter). A restart empties it.
MEMINFO=${MEMINFO:-/proc/meminfo}        # (tests point it at a file of their own)
mem_bytes() {    # a docker memory size (420g, 512m, 1t, bytes) in bytes; nothing if it is not one
  local v=${1,,} n u
  n=${v%%[!0-9]*}; u=${v#"$n"}
  [ -n "$n" ] || return 1
  case "$u" in ""|b) echo $n;; k|kb) echo $((n << 10));; m|mb) echo $((n << 20));; g|gb) echo $((n << 30));;
    t|tb) echo $((n << 40));; *) return 1;; esac
}
meminfo_kb() { awk -v k="$1:" '$1 == k {print $2; exit}' "$MEMINFO" 2>/dev/null; }
# RTX band (K31_BAND_N > 0): a sidecar container on the RTX PRO 6000 holds K31_BAND_N 2-bit records per layer (the
# experts ranked K31_HBM .. K31_HBM + N - 1 by K31_RANK) and serves the engine's band calls through a /dev/shm mailbox
RTX=${RTX:-$(gpu_uuid "RTX PRO 6000")}
SIDECAR_BUILD=${SIDECAR_BUILD:-$REPO/build/sidecar}   # build.sh writes the sidecar's libraries here
BAND_SEG=${BAND_SEG:-/dev/shm/k31band}
[ "${K31_BAND_N:-0}" -gt 0 ] && export K31_BAND=$BAND_SEG

band_down() {
  if docker inspect $NAME-band >/dev/null 2>&1; then
    docker stop -t 60 $NAME-band >/dev/null 2>&1
    mkdir -p $STATE/logs; docker logs $NAME-band > $STATE/logs/$NAME-band-$(date +%Y%m%d-%H%M%S).log 2>&1
    docker rm -f $NAME-band >/dev/null 2>&1
    log "band sidecar down"
  fi
}

band_up() {
  [ "${K31_BAND_N:-0}" -gt 0 ] || return 0
  band_down
  [ -n "$RTX" ] || { log "no RTX PRO 6000 found (nvidia-smi); set RTX to its UUID or K31_BAND_N=0"; return 1; }
  mkdir -p $STATE/band-home
  log "starting the RTX band sidecar: $K31_BAND_N records per layer"
  docker run -d --name $NAME-band --restart no --entrypoint python3 --ipc host --cpuset-cpus ${BAND_CPUS:-48-49} \
    --memory 24g --ulimit core=0 --ulimit memlock=-1:-1 --user $RUN_AS -e HOME=/work/home -e CUDA_MODULE_LOADING=EAGER \
    -e BAND_READAHEAD=${BAND_READAHEAD:-0} -e K31_FADV_RANDOM=${K31_FADV_RANDOM:-0} -e K31_ODIRECT=${K31_ODIRECT:-1} \
    -e K31_BAND_RING=${K31_BAND_RING:-0} \
    -e K31_BAND_BULK=${K31_BAND_BULK:-0} -e K31_BAND_BULK_ROWS=${K31_BAND_BULK_ROWS:-4096} \
    --device nvidia.com/gpu=$RTX -v $REPO/sidecar:/work/code:ro -v $SIDECAR_BUILD:/work/build:ro \
    -v $STATE/band-home:/work/home -v $D:/engine:ro -v $HI2_DIR:/hi2:ro \
    -v ${RANK_DIR:-$REPO/tools/runner/universes}:/rank:ro -w /work/code ${BAND_IMG:-$IMG} -m band.sidecar \
    --build /work/build --hi2 /hi2 --rank ${K31_RANK:-/rank/rank-native.json} --hbm ${K31_HBM:-115} ${K31_HBM_MAP:+--hbm-map $K31_HBM_MAP} ${K31_BAND_MAP:+--band-map $K31_BAND_MAP} --n $K31_BAND_N \
    --seg $BAND_SEG >/dev/null
}

down() {
  docker stop -t 30 $NAME >/dev/null 2>&1
  if docker inspect $NAME >/dev/null 2>&1; then
    mkdir -p $STATE/logs; docker logs $NAME > $STATE/logs/$NAME-$(date +%Y%m%d-%H%M%S).log 2>&1
  fi
  docker rm -f $NAME >/dev/null 2>&1
  band_down
  log "down"
}

recover_warmup() {
  # RecoverSSM: vLLM compiles its commit kernels at the first step that samples, not in its own warm-up,
  # and their variants for a step that mixes a prompt chunk with decode rows at the first such step. Two requests
  # before "ready" do it: one decodes while a ~600-token prompt is read beside it. A failed request stops the start.
  local t0=$(date +%s) a b
  _wu_req() { curl -s -m 600 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d "$1" \
    | python3 -I -c 'import json, sys
try:
    d = json.load(sys.stdin); c = d["choices"][0]
    print("ok" if c.get("finish_reason") and d.get("usage", {}).get("completion_tokens") else "no tokens: " + json.dumps(d)[:200])
except Exception as e:
    print(f"no answer: {type(e).__name__}")'; }
  _wu_req '{"model":"kimi-k3.1-pro","messages":[{"role":"user","content":"Count from 1 to 300, separated by spaces."}],"max_tokens":600,"temperature":0,"reasoning_effort":"none"}' > $STATE/.recover-warmup-a &
  sleep 2
  b=$(_wu_req "$(python3 -I -c 'import json; print(json.dumps({"model": "kimi-k3.1-pro", "max_tokens": 8, "temperature": 0,
    "reasoning_effort": "none", "messages": [{"role": "user", "content": "The harbour log lists tides, ferries and boats. " * 60
    + "How many times is the word ferries in the text above? Answer with a number."}]}))')")
  wait
  a=$(cat $STATE/.recover-warmup-a 2>/dev/null); rm -f $STATE/.recover-warmup-a
  if [ "$a" != ok ] || [ "$b" != ok ]; then
    log "RecoverSSM: the warm-up requests failed (decoding: ${a:-no answer}; prompt beside it: ${b:-no answer}); the server is left running for its log"
    return 1
  fi
  log "RecoverSSM: warm-up requests answered in $(( $(date +%s) - t0 )) s (the commit kernels are compiled)"
  _rl=$(docker logs $NAME 2>&1 | grep -aE "KDA RecoverSSM (verify and commit|verify records)" | head -2 | sed 's/^.*\] //' | tr '\n' ' ')
  [ -n "$_rl" ] && log "$_rl"
  return 0
}
vision_warmup() {
  # VISION=1: the first prompt of a new size compiles the expert kernels for that size (DeepGEMM's MegaMoE, one per
  # layer; they are kept in STATE, so this happens once per install), and image requests often come in sizes that text
  # had not met: in our tests the first image request took 29 s, the first with two images 169 s, the first image of
  # 4000x3000 24 s. Three requests before "ready" take that time instead of the first users: one image of 448x448, two
  # images in one request, one image of 4000x3000 (each a plain-colour PNG, 2 tokens answered); on later starts they
  # take seconds. A failed request stops the start.
  local t0=$(date +%s) t1 f r w=$STATE/vision/warmup took=""
  mkdir -p $w
  python3 -I - "$w" <<'EOF' || { log "images: could not write the warm-up requests in $w"; return 1; }
import base64, json, struct, sys, zlib
def png(w, h, rgb):
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress((b"\0" + bytes(rgb) * w) * h)) + chunk(b"IEND", b""))
def image(w, h, rgb):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png(w, h, rgb)).decode()}}
for name, images in (("one", [image(448, 448, (200, 40, 40))]),
                     ("two", [image(448, 448, (40, 160, 40)), image(320, 240, (40, 40, 200))]),
                     ("large", [image(4000, 3000, (240, 240, 230))])):
    with open(f"{sys.argv[1]}/{name}.json", "w") as f:
        json.dump({"model": "kimi-k3.1-pro", "max_tokens": 2, "temperature": 0, "reasoning_effort": "none",
                   "messages": [{"role": "user", "content": images + [{"type": "text", "text": "Which colours? One word each."}]}]}, f)
EOF
  for f in one $([ "$VISION_IMAGES" -ge 2 ] && echo two) large; do     # (VISION_IMAGES=1: vLLM refuses two)
    t1=$(date +%s)
    r=$(curl -s -m 900 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d @$w/$f.json \
      | python3 -I -c 'import json, sys
try:
    d = json.load(sys.stdin)
    if not d.get("choices"):
        print("no answer: " + json.dumps(d)[:200])
    else:
        ok = d["choices"][0].get("finish_reason") and d.get("usage", {}).get("prompt_tokens", 0) > 64
        print("ok" if ok else "no image in the answer: " + json.dumps(d)[:200])
except Exception as e:
    print(f"no answer: {type(e).__name__}")')
    [ "$r" = ok ] || { log "images: the warm-up request ($f) failed: $r; the server is left running for its log"; return 1; }
    took="$took${took:+, }$f $(( $(date +%s) - t1 )) s"
  done
  log "images: warm-up requests answered in $(( $(date +%s) - t0 )) s ($took)"
  return 0
}
up() {
  mkdir -p $STATE/{vllm,flashinfer,triton,dg,nv,torch_ext}
  SPEC_ARGS=()
  [ -n "${SPEC:-}" ] && SPEC_ARGS=(--speculative-config "$SPEC")
  # DRAFT_REJECT=block: the drafter card's rejection sampler (vLLM rejection_sample_method; default standard)
  # DRAFTS=n: the DSpark drafter (DRAFT dir, mounted at /draft) with n draft tokens per step, as tomcupr's recipe
  # DRAFT_SAMPLE=greedy: vLLM's argmax drafts, verified against a one-hot q (default probabilistic: drafts sampled at
  # the request's temperature, their logits cached for the verifier)
  # SPEC_EXTRA: more fields for the speculative config, e.g. '"enable_adaptive_verification":true' (vLLM sizes each
  # step's verify block from the drafter's confidence and a measured cost curve)
  [ -n "${DRAFTS:-}" ] && SPEC_ARGS=(--speculative-config "{\"model\":\"/draft\",\"num_speculative_tokens\":$DRAFTS,\"method\":\"dspark\",\"draft_sample_method\":\"${DRAFT_SAMPLE:-probabilistic}\"${DRAFT_REJECT:+,\"rejection_sample_method\":\"$DRAFT_REJECT\"}${SPEC_EXTRA:+,$SPEC_EXTRA}}")
  # KDA_RECOVER (since 1.7 on by default): vLLM's RecoverSSM path for the linear-attention (KDA) layers
  # (--use-replayssm). A running conversation keeps one saved state instead of one per draft position: each decode
  # step checks the drafts from that one state without saving a state per row, and after sampling one commit rebuilds
  # the state for the accepted tokens. It needs drafts. Unset: on whenever the profile has drafts (every shipped
  # profile does), off with one line otherwise. 1: on (the start stops if there are no drafts). 0 or empty: off, and
  # the server starts exactly as 1.6 did.
  RECOVER_ARGS=()
  RECOVER_ON=0
  case "${KDA_RECOVER-auto}" in
    auto) if [ -n "${DRAFTS:-}" ]; then
            RECOVER_ARGS=(--use-replayssm); RECOVER_ON=1
            log "RecoverSSM: on (a running conversation keeps 1 saved state instead of $((DRAFTS + 1))); KDA_RECOVER=0 turns it off"
          else
            log "RecoverSSM: off: this profile runs without drafts, which RecoverSSM needs"
          fi ;;
    0|"") log "RecoverSSM: off (KDA_RECOVER=${KDA_RECOVER:-<empty>})" ;;
    1) [ -n "${DRAFTS:-}" ] || { log "KDA_RECOVER=1 needs drafts: RecoverSSM rebuilds the saved state for the accepted draft tokens, and vLLM refuses it without them. Set DRAFTS=n (every shipped profile has drafts), or leave KDA_RECOVER unset."; return 1; }
       RECOVER_ARGS=(--use-replayssm); RECOVER_ON=1
       log "RecoverSSM: on (KDA_RECOVER=1; a running conversation keeps 1 saved state instead of $((DRAFTS + 1)))" ;;
    *) log "KDA_RECOVER=$KDA_RECOVER: 0 turns RecoverSSM off, 1 on; unset leaves it on whenever there are drafts"; return 1 ;;
  esac
  # HARNESS=1 (harness/sweep.sh): the KLD harness's forced-token logits processor and 64 log-probs per token; serving
  # runs leave both out
  HARNESS_ARGS=()
  [ "${HARNESS:-0}" = 1 ] && HARNESS_ARGS=(--max-logprobs ${MAX_LOGPROBS:-64} --logits-processors ${LOGITS_PROCS:-k31_engine.force:ForceTokens})
  # PREFIX_UNIT: prefix-cache hits land on multiples of this many tokens (vLLM --prefix-match-unit); without it they land
  # on the hybrid KV blocks (16,384 tokens here), so a repeated long prompt recomputes up to 16K tokens
  PREFIX_UNIT=${PREFIX_UNIT-64}
  # ALLOC_CONF: PyTorch's CUDA allocator settings for the engine (PYTORCH_CUDA_ALLOC_CONF; unset = PyTorch's defaults).
  # ALLOC_CONF=expandable_segments:True lets freed blocks of any size be merged and reused: the default allocator
  # keeps blocks cached for one step shape that other shapes cannot use (3.4 GiB at a prompt chunk's peak)
  # GEN_DEFAULTS: the sampling a request gets when it sets none (vLLM --override-generation-config): temperature 1.0,
  # top-p 0.95, the model card's evaluation setting and the benchmarks' (requests may still send any value); empty =
  # vLLM's own defaults (top-p 1.0)
  GEN_DEFAULTS=${GEN_DEFAULTS-'{"temperature":1.0,"top_p":0.95}'}
  GEN_ARGS=()
  [ -n "$GEN_DEFAULTS" ] && GEN_ARGS=(--override-generation-config "$GEN_DEFAULTS")
  mkdir -p $KLD_DIR
  [ -z "${DRAFTS:-}" ] || [ -n "$DRAFT" ] || { log "DRAFTS needs DRAFT (the DSpark drafter checkpoint) in config.env"; return 1; }
  case "${K31_EXACT_SRC:-}" in
    "") if [ -n "$NATIVE" ]; then _src=native; else _src=store; fi ;;
    native|store) _src=$K31_EXACT_SRC ;;
    *) log "K31_EXACT_SRC=$K31_EXACT_SRC: native reads the experts in GPU memory from the official checkpoint (NATIVE), store rebuilds them from the record store (HI2_DIR); unset picks native when NATIVE is set, else store"; return 1 ;;
  esac
  if [ $_src = store ]; then
    [ "${K31_MODE:-hbm}" = staged ] || { log "Rebuilding the experts in GPU memory from the record store needs K31_MODE=staged, which every shipped profile sets; this one runs mode ${K31_MODE:-hbm}. Set NATIVE to the official checkpoint in config.env to read them from there."; return 1; }
    [ -d "$HI2_DIR" ] || { log "missing $HI2_DIR"; return 1; }
    _sf=$(python3 -I "$D/k31_engine/storefiles.py" "$HI2_DIR" ${K31_REC_FMT:+--format $K31_REC_FMT}) || { log "$_sf"; return 1; }
    log "experts in GPU memory: rebuilt from the record store's hi2 + lo2 records, the same bits as the official checkpoint ($_sf)$([ -n "$NATIVE" ] && echo "; NATIVE is set but not read (K31_EXACT_SRC=store)")"
    export K31_EXACT_SRC=store
    NATIVE=
  else
    [ -n "$NATIVE" ] || { log "K31_EXACT_SRC=native needs NATIVE (the official moonshotai/Kimi-K3.1-Pro checkpoint) in config.env. Without the checkpoint, leave K31_EXACT_SRC unset: the engine then rebuilds the experts in GPU memory from the record store."; return 1; }
    [ -e "$NATIVE" ] || { log "NATIVE=$NATIVE (the official checkpoint) does not exist. If you deleted it after building the record store, remove the NATIVE line from config.env: the engine then rebuilds the experts in GPU memory from the record store, bit for bit the same."; return 1; }
    log "experts in GPU memory: read from the official checkpoint (NATIVE); without NATIVE they are rebuilt from the record store, the same bits"
  fi
  for p in $MODEL $NATIVE ${DRAFTS:+$DRAFT} $HI2_DIR ${MEANS_DIR:+$MEANS_DIR}; do   # docker would create missing paths as root
    [ -e "$p" ] || { log "missing $p"; return 1; }
  done
  # K31_MM_ALLT=1 / K31_MM_FEW_COMBINE=1 (1.5, K: designs C1 / C3): the K build of the fork's two headers
  # (overlay/megamoe_k31_k: overlay/megamoe_k31's plus C1's and C3's blocks, a separate JIT instantiation of every
  # MegaMoE kernel); without the flags the fork's headers as they are (v1.4's)
  FORK_INC=$D/overlay/megamoe_k31/include/deep_gemm
  if [ "${K31_MM_ALLT:-0}" = 1 ] || [ "${K31_MM_FEW_COMBINE:-0}" = 1 ]; then
    [ -n "${MEGAMOE_FORK:-}" ] || { log "K31_MM_ALLT / K31_MM_FEW_COMBINE need MEGAMOE_FORK=1 (C1 / C3 are built into the fork's headers)"; return 1; }
    FORK_INC=$D/overlay/megamoe_k31_k/include/deep_gemm
  fi
  KV_ARGS=()
  ENGINE_MEM=${MEM_LIMIT:-}
  _total=$(meminfo_kb MemTotal); _total=$(( ${_total:-0} * 1024 ))
  _lim=0
  if [ -n "${MEM_LIMIT:-}" ]; then
    _lim=$(mem_bytes "$MEM_LIMIT") || { log "MEM_LIMIT=$MEM_LIMIT: not a memory size (420g, 430000m, ...)"; return 1; }
  fi
  unset K31_KV_HOST K31_KV_HOST_GB K31_KV_HOST_AUTO
  _kv=${KV_HOST_GB-auto}
  case "$_kv" in
    0|"") log "KV store in host memory: off (KV_HOST_GB=${_kv:-<empty>})" ;;
    auto)
      _cap=${K31_KV_HOST_AUTO_GB:-44}; _min=${K31_KV_HOST_MIN_GB:-20}
      if [ $_lim -gt 0 ] && [ $_total -gt 0 ]; then
        _room=$(( (_total - _lim) >> 30 )); [ $_room -lt 0 ] && _room=0
        [ $_room -lt $_cap ] && _cap=$_room
      fi
      if [ $_cap -lt $_min ]; then
        log "KV store in host memory: off. The engine's memory limit (MEM_LIMIT $MEM_LIMIT) leaves $_cap GiB of this host's $((_total >> 30)) GiB, under the $_min GiB a useful store needs. KV_HOST_GB=N sets a size."
      else
        KV_ARGS=(--kv-offloading-size $_cap --kv-offloading-backend native)
        export K31_KV_HOST=1 K31_KV_HOST_GB=auto K31_KV_HOST_AUTO=1
        if [ $_lim -gt 0 ]; then
          _new=$(( _lim + (_cap << 30) ))
          if [ $((_new % (1 << 30))) = 0 ]; then ENGINE_MEM=$((_new >> 30))g; else ENGINE_MEM=$_new; fi
        fi
        _ml=""; [ -n "$ENGINE_MEM" ] && _ml="; engine memory limit $MEM_LIMIT + $_cap GiB = $ENGINE_MEM"
        log "KV store in host memory: automatic, up to $_cap GiB (sized after the model loads)$_ml"
      fi ;;
    *[!0-9]*) log "KV_HOST_GB=$KV_HOST_GB: give a whole number of GiB (0 turns the store off, unset sizes it automatically)"; return 1 ;;
    *)
      KV_HOST_GB=$((10#$_kv))
      KV_ARGS=(--kv-offloading-size $KV_HOST_GB --kv-offloading-backend native)
      export K31_KV_HOST=1 K31_KV_HOST_GB=$KV_HOST_GB
      if [ $_lim -gt 0 ]; then
        _new=$(( _lim + (KV_HOST_GB << 30) ))
        if [ $((_new % (1 << 30))) = 0 ]; then ENGINE_MEM=$((_new >> 30))g; else ENGINE_MEM=$_new; fi
        if [ $_total -gt 0 ] && [ $_new -gt $_total ]; then
          _fit=$(( (_total - _lim) >> 30 ))
          log "KV_HOST_GB=$KV_HOST_GB does not fit: the engine's memory limit would become $ENGINE_MEM (MEM_LIMIT $MEM_LIMIT + $KV_HOST_GB GiB), more than this host's $((_total >> 30)) GiB. MEM_LIMIT is the engine's memory without the store; $([ $_fit -gt 0 ] && echo "KV_HOST_GB=$_fit or less fits beside it" || echo "there is no room for a store beside it: KV_HOST_GB=0"), or leave KV_HOST_GB unset to size it automatically."
          return 1
        fi
        log "KV store in host memory: KV_HOST_GB=$KV_HOST_GB; the engine's memory limit $MEM_LIMIT + $KV_HOST_GB GiB = $ENGINE_MEM"
      else
        if [ $_total -gt 0 ] && [ $(( (KV_HOST_GB + 20) << 30 )) -gt $_total ]; then
          log "KV_HOST_GB=$KV_HOST_GB does not fit in this host's $((_total >> 30)) GiB with 20 GiB to spare; KV_HOST_GB=0 turns the store off."
          return 1
        fi
        log "KV store in host memory: KV_HOST_GB=$KV_HOST_GB (no memory limit for the engine)"
      fi ;;
  esac
  band_up || { log "the band sidecar did not start"; return 1; }
  if [ "$VISION" = 1 ]; then
    if [ -n "${VISION_PREP:-}" ]; then                 # the checkpoint's image settings with the patch limit changed
      mkdir -p "$(dirname "$VISION_PREP")"
      python3 -I -c 'import json, sys
c = json.load(open(sys.argv[1]))
c["media_proc_cfg"]["in_patch_limit"] = int(sys.argv[2])
json.dump(c, open(sys.argv[3], "w"), indent=2)' "$MODEL/preprocessor_config.json" "$VISION_PATCHES" "$VISION_PREP" \
        || { log "VISION_PATCHES: cannot read $MODEL/preprocessor_config.json"; return 1; }
    fi
    log "images on (VISION=1): up to $VISION_IMAGES a request${VISION_PATCHES:+, $VISION_PATCHES patches an image at most}; ${VISION_GB} GiB of GPU memory for the vision tower and its encoder, taken from the keys and values (KV_BYTES ${KV_BYTES:-unset}${KV_BYTES:+, MAXLEN $MAXLEN})"
  fi
  log "starting: profile $PROFILE, model $MODEL, mode ${K31_MODE:-hbm}, port $PORT"
  docker run -d --name $NAME --restart no --device nvidia.com/gpu=$GB --ipc host --network host \
    --cap-add SYS_NICE --cap-add IPC_LOCK --ulimit memlock=-1 --ulimit stack=67108864 --ulimit core=0 \
    --security-opt label=disable ${ENGINE_MEM:+--memory $ENGINE_MEM} ${CPUS:+--cpuset-cpus $CPUS} \
    -v $MODEL:/model:ro ${VISION_PREP:+-v $VISION_PREP:/model/preprocessor_config.json:ro} ${NATIVE:+-v $NATIVE:/native:ro} -v $D:/engine:ro ${DRAFTS:+-v $DRAFT:/draft:ro} -v ${RANK_DIR:-$REPO/tools/runner/universes}:/rank:ro \
    -v $STATE/vllm:/root/.cache/vllm -v $STATE/flashinfer:/root/.cache/flashinfer -v $STATE/triton:/root/.triton \
    -v $STATE/dg:/root/.deep_gemm -v $STATE/nv:/root/.nv -v $STATE/torch_ext:/torch_ext -e TORCH_EXTENSIONS_DIR=/torch_ext \
    -v $KLD_DIR:/kl ${MEANS_DIR:+-v $MEANS_DIR:/means:ro} -v $HI2_DIR:/hi2:ro -e K31_HI2=/hi2 -e K31_BANK=${K31_BANK:-300} -e K31_STRONG=${K31_STRONG:-3} \
    -e K31_PROMOTE=${K31_PROMOTE:-0} -e K31_HALFLIFE=${K31_HALFLIFE:-32} -e K31_DG_SMS=${K31_DG_SMS:-0} \
    -e K31_MERGE_BLOCKS=${K31_MERGE_BLOCKS:-152} -e K31_TIMING=${K31_TIMING:-1} \
    ${OVERLAY:+-v $OVERLAY:/usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_situ.cuh:ro} \
    ${MEGAMOE_FORK:+-v $FORK_INC/impls/sm100_fp8_fp4_mega_moe_situ.cuh:/usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_situ.cuh:ro -v $FORK_INC/scheduler/mega_moe.cuh:/usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh:ro} \
    -e PYTHONPATH=/engine/hook:/engine -e K31_ENGINE=1 -e K31_MODE=${K31_MODE:-hbm} ${NATIVE:+-e K31_NATIVE=/native} \
    -e K31_RANK=${K31_RANK:-/rank/rank-native.json} -e K31_HBM=${K31_HBM:-115} ${K31_ROWMAP:+-e K31_ROWMAP=$K31_ROWMAP} \
    -e HF_HUB_OFFLINE=1 -e VLLM_LOGGING_LEVEL=INFO -e PYTHONUNBUFFERED=1 ${EXTRA:-} \
    ${ALLOC_CONF:+-e PYTORCH_CUDA_ALLOC_CONF=$ALLOC_CONF} \
    ${K31_KV_HOST:+-e VLLM_USE_SIMPLE_KV_OFFLOAD=1} \
    $(env | grep -o "^K31_[A-Z0-9_]*" | grep -vxE "K31_(MODE|NATIVE|RANK|HBM|ROWMAP|HI2|BANK|STRONG|PROMOTE|HALFLIFE|DG_SMS|MERGE_BLOCKS|TIMING)" | sed "s/^/-e /" | tr "\n" " ") \
    --entrypoint /usr/bin/numactl $IMG --membind=0 \
    vllm serve /model --served-model-name kimi-k3.1-pro derpk31pro --trust-remote-code "${VISION_ARGS[@]}" \
    --tensor-parallel-size 1 --moe-backend deep_gemm_mega_moe --enable-expert-parallel \
    --quantization ${QUANT:-fp8_per_block} ${QUANT_CONFIG:+--quantization-config "$QUANT_CONFIG"} --kv-cache-dtype ${KV_DTYPE:-fp8} \
    --gpu-memory-utilization ${GPU_UTIL:-0.92} ${KV_BYTES:+--kv-cache-memory-bytes $KV_BYTES} \
    --max-model-len $MAXLEN --max-num-seqs ${MAX_SEQS:-4} --max-num-batched-tokens ${MAX_BATCHED:-2048} \
    --disable-flashinfer-autotune ${EAGER:+--enforce-eager} "${SPEC_ARGS[@]}" "${RECOVER_ARGS[@]}" ${PREFIX_UNIT:+--prefix-match-unit $PREFIX_UNIT} \
    "${KV_ARGS[@]}" \
    "${HARNESS_ARGS[@]}" "${GEN_ARGS[@]}" \
    --tool-call-parser kimi_k3 --reasoning-parser kimi_k3 --enable-auto-tool-choice \
    --host ${HOST:-127.0.0.1} --port $PORT ${SERVE_EXTRA:+"$SERVE_EXTRA_FLAG"} ${SERVE_EXTRA:+"$SERVE_EXTRA"} >/dev/null || return 1
  for i in $(seq 1 360); do
    if [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health)" = 200 ]; then
      if [ "$RECOVER_ON" = 1 ]; then recover_warmup || return 1; fi
      if [ "$VISION" = 1 ]; then vision_warmup || return 1; fi
      log "ready on :$PORT after $((i * 10)) s"
      if [ -n "${K31_KV_HOST:-}" ]; then     # what the store got (the engine's own line)
        _kvl=$(docker logs $NAME 2>&1 | grep -aE "K31_KV_HOST (KV store in host memory|the KV store in host memory is off)" | tail -1)
        [ -n "$_kvl" ] && log "${_kvl#*K31_KV_HOST }"
      fi
      return 0
    fi
    if [ "$(docker inspect -f '{{.State.Status}}' $NAME 2>/dev/null)" != running ]; then
      log "server died"; docker logs $NAME 2>&1 | grep -vE "^\s*$" | tail -40; return 1
    fi
    sleep 10
  done
  log "not ready after 60 min"; return 1
}

case "${1:-}" in
  up) up ;;
  down) down ;;
  status) docker ps -a --filter name=$NAME --format '{{.Names}} {{.Status}}'; curl -s http://127.0.0.1:$PORT/v1/models | head -c 300; echo ;;
  logs) docker logs --tail "${2:-60}" $NAME 2>&1 ;;
  *) sed -n 2,6p "$0"; exit 1 ;;
esac
