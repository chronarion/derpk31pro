"""K31_DSA_CHAIN=1 (docs/decode-kernels.md, "The sparse-attention layers"): a decode step's attention in the 24 DSA layers
as two branches that meet at the sparse attention. From DerpK31Duo, for one station.

Without it (dsa_fused._fused_forward) the steps run in one line: qkv_a -> norms -> q_b -> wq -> prologue -> scores -> top-k
-> its ids to cache rows -> W_UK -> FP8 query -> attention -> W_UV -> gate -> o_proj, with g_proj on a side stream. With it,
after qkv_a (whose int8 GEMV makes the index key projection's 160 rows too):
  the index branch, on its own stream: one kernel (csrc/dsaq.cu) for the q norm, wq in int8, the FP8 index query and the
    index keys' new rows; vLLM's fused scorer, on 56 processors, and its top-k, which writes rows of the MLA cache itself;
  the query branch, on the main stream: one kernel (csrc/dsaq.cu) for the two norms, q_b in int8, W_UK, the FP8 query and
    the MLA cache's new rows; behind it g_proj starts on a stream of its own (its input is quantized beside qkv_a);
then FlashInfer's attention, split over at most 56 processors so that it runs beside g_proj, which holds 96 of the 152,
and W_UV with the gate in one kernel (vLLM's MlaValue).

What changes in the numbers: the two query kernels give the same bits as the kernels they replace. The indexer's two small
projections are int8 (wq was FP8, wkv BF16), so past 2,048 tokens of context the last of the 2,048 picked positions can
differ; FlashInfer scales its FP8 probabilities by parts of a row's positions, and on 56 processors a row has fewer parts;
W_UV and the gate round once instead of twice.

It takes a uniform decode step (each conversation brings 1 + DRAFTS rows) of up to K31_DSA_CHAIN_ROWS (20) rows, in a full
CUDA graph or eager. Every other call keeps dsa_fused's path: prompt pieces, mixed steps, vLLM's breakable graphs, and every
call with MXFP4 index keys (KV_FORMAT=fp8i4). Needs K31_DSA_FUSED=1 and int8 for qkv_a and q_b (K31_DENSE_FMT)."""
from __future__ import annotations

import os
import sys
import time
import types

import torch

from . import dsaq

ON = os.environ.get("K31_DSA_CHAIN", "0") == "1"
MAXROWS = min(dsaq.MAXT, int(os.environ.get("K31_DSA_CHAIN_ROWS", "20")))
# The blocks FlashInfer's attention splits a step's keys over (steps of up to ATTN_ROWS rows), and the indexer's scorer:
# one a processor, so that both fit beside g_proj's 96 (0: one for each of the 152)
ATTN_SMS, ATTN_ROWS = int(os.environ.get("K31_DSA_ATTN_SMS", "56")), 6
SCORE_SMS = int(os.environ.get("K31_DSA_SCORE_SMS", "56"))
FP8 = torch.float8_e4m3fn
QR, KVR, PE, HEADS, PAD, QK, V = 1536, 512, 64, 96, 128, 192, 128
NP = QR + KVR + PE                                         # qkv_a's rows; behind them wkv's 160 (key 128, weights 32), 32 of zeros
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"shapes": frozenset(), "qs": (), "streams": None, "query": None, "ones": None, "value": {}, "said": set()}


def _host():
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common import host
    return host


def _laid(layer) -> bool:
    """Whether W_UK and W_UV lie as the kernels read them: [head][output][512]."""
    uk, uv = layer.W_UK_T, layer.W_UV
    return uk.stride(2) == 1 and uk.stride(1) == KVR and uv.stride(1) == 1 and uv.stride(2) == KVR


def lay(layer) -> None:
    """W_UK and W_UV as views of kv_b_proj's rows, [head][256 outputs][512]: the same values. (vLLM reads them out of the
    FP8 kv_b_proj with an identity matrix, so they are views of [512][head][256].) The old storage goes with its views."""
    if not _laid(layer):
        uk, uv = layer.W_UK_T, layer.W_UV
        kvb = torch.cat([uk.data, uv.data.transpose(1, 2)], 1)
        uk.data, uv.data = kvb[:, :128], kvb[:, 128:].transpose(1, 2)


def why_not(w) -> str | None:
    """Why the chain cannot run this layer (a MultiHeadLatentAttentionWrapper on dsa_fused's path), or None."""
    ix, layer = w.indexer, w.mla_attn
    if getattr(ix, "use_fp4_cache", False):
        return "MXFP4 index keys (KV_FORMAT=fp8i4)"
    kv, uk, uv, norm, wkv = layer.kv_cache, layer.W_UK_T, layer.W_UV, ix.k_index_norm, ix.wkv_index.weight
    int8 = {n: (i[0].N, i[0].K, i[0].spw) for n, i in
            ((n, getattr(getattr(w, n), "_k31_i8", None)) for n in ("fused_qkv_a_proj", "q_b_proj")) if i is not None}
    wq = getattr(ix.wq_index, "_k31_wq8", None)
    checks = [
        ((w.q_lora_rank, w.kv_lora_rank, w.qk_rope_head_dim, w.num_heads, w.qk_head_dim, w.v_head_dim)
         == (QR, KVR, PE, HEADS, QK, V), "other shapes"),
        (int8.get("fused_qkv_a_proj") == (NP, wkv.shape[1], 4), "qkv_a is not in int8 (K31_DENSE_FMT)"),
        (int8.get("q_b_proj") == (HEADS * QK, QR, 4), "q_b is not in int8 (K31_DENSE_FMT)"),
        (wq is not None and (wq.N, wq.K, wq.spw) == (4096, QR, 4), "no int8 copy of wq's weights (fp6.py)"),
        (tuple(wkv.shape) == (160, wkv.shape[1]) and wkv.dtype == torch.bfloat16, f"wkv {tuple(wkv.shape)} {wkv.dtype}"),
        (kv.dim() == 3 and kv.shape[2] == KVR + PE and kv.stride(2) == 1 and kv.stride(1) == KVR + PE
         and kv.shape[1] & (kv.shape[1] - 1) == 0, f"MLA cache {tuple(kv.shape)} strides {tuple(kv.stride())}"),
        (tuple(uk.shape) == (HEADS, 128, KVR) and tuple(uv.shape) == (HEADS, KVR, V)
         and uk.dtype == uv.dtype == torch.bfloat16, f"W_UK {tuple(uk.shape)}, W_UV {tuple(uv.shape)} {uk.dtype}"),
        (w.q_a_layernorm.variance_epsilon == w.kv_a_layernorm.variance_epsilon
         and all(t.weight.dtype == torch.bfloat16 for t in (w.q_a_layernorm, w.kv_a_layernorm)), "the norms"),
        (norm.weight.dtype == torch.float32 and norm.bias.dtype == torch.float32, "the index key norm's dtype"),
        (ix.padded_index_num_heads == 32 and abs(ix.index_softmax_scale * ix.indexer_weight_scale * 64 - 1) < 1e-6,
         "the index weights' scale"),
    ]
    return next((why for ok, why in checks if not ok), None)


class Chain:
    """One DSA layer's prepared operands: its scorer and top-k (as rows of the MLA cache), its weights, static views."""

    def __init__(self, w, shapes, rows: int, dev):
        self.w, ix, layer = w, w.indexer, w.mla_attn
        kv, norm, to = layer.kv_cache, ix.k_index_norm, _host().to_cute
        self.page, self.block_rows = kv.shape[1], kv.stride(0) // kv.shape[2]
        self.kv8, self.ik8 = kv.view(torch.uint8), ix.k_cache.kv_cache.view(torch.uint8)
        self.at = kv.data_ptr(), ix.k_cache.kv_cache.data_ptr()
        self.uv_c = to(layer.W_UV)
        self.eps = float(w.q_a_layernorm.variance_epsilon)
        self.nw, self.nb, self.eps_k = norm.weight.data, norm.bias.data, float(norm.eps)
        self.qb8, self.wq8 = w.q_b_proj._k31_i8[0], ix.wq_index._k31_wq8
        self.f = scorer(ix, shapes, rows, dev, self.page)
        self.qkvk = qkvk(w.fused_qkv_a_proj._k31_i8[0], ix.wkv_index.weight)


def scorer(ix, shapes, rows: int, dev, page: int):
    """vLLM's fused indexer (scores, top-k) of a layer, its top-k as rows of the MLA cache (pages of `page` tokens)."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import indexer as up
    f = up.FusedIndexer(ix, () if SCORE_SMS else set(shapes), dev, rows, hold=set(shapes), page=page)
    if SCORE_SMS:
        f.ctas = SCORE_SMS
        f.kernels = {shape: f.compile(*shape) for shape in sorted(shapes)}
    return f


def qkvk(a, wkv):
    """qkv_a's int8 rows and the index key projection's (wkv, quantized alike), as one int8 weight of 2,304 rows; qkv_a's
    own codes and scales become views of it."""
    from . import w8i
    q, sc, spw = w8i.quantize(torch.cat([wkv.detach().float(), wkv.new_zeros(32, wkv.shape[1]).float()]))
    assert spw == a.spw == 4
    m = object.__new__(w8i.I8W)
    m.N, m.K, m.spw, m.rows = NP + 192, a.K, 4, a.rows
    m.q, m.s = torch.cat([a.q, q]), torch.cat([a.s, sc])
    a.q, a.s = m.q[:a.q.numel()], m.s[:NP]
    m.y32 = torch.zeros(8 * m.N, dtype=torch.float32, device=m.q.device)
    m.ctr = torch.zeros(m.N // 16, dtype=torch.int32, device=m.q.device)
    m.shape, m.nbytes = (m.N, m.K), m.q.numel() + 4 * m.s.numel()
    return m


def shapes_for(max_seqs: int, drafts: int) -> list:
    """The steps the chain takes, (rows, rows a conversation): 1 .. max_seqs conversations of 1 + drafts rows each."""
    q = 1 + max(0, int(drafts))
    return [(n * q, q) for n in range(1, max(1, int(max_seqs)) + 1) if n * q <= MAXROWS]


def prepare(wrappers, max_seqs: int, drafts: int, log=None) -> int:
    """With the KV cache allocated and before graph capture (hook.py's capture_model): the chain of every DSA layer in
    `wrappers`, its kernels compiled and launched once. A layer whose operands are not what the kernels read keeps
    dsa_fused's path, and so does every layer if building them fails: the log says why. -> the layers that have one."""
    log, t0 = log or _LOG, time.time()
    if not wrappers:
        log("K31_DSA_CHAIN: off: no DSA layer is on dsa_fused's path (K31_DSA_FUSED=1)")
        return 0
    chains, not_for, shapes = [], {}, shapes_for(max_seqs, drafts)
    try:
        chains, shapes = build(wrappers, shapes, not_for)
    except Exception as ex:  # noqa: BLE001
        chains, not_for = [], {"every layer": f"{type(ex).__name__}: {ex}"}
    for c in chains:
        c.w._k31_chain = c
    for who, why in list(not_for.items())[:3]:
        log(f"K31_DSA_CHAIN: not built for {who} ({why}): dsa_fused's path there"
            + (f"; {len(not_for) - 3} more layers alike" if len(not_for) > 3 and who == list(not_for)[2] else ""))
    if chains:
        log(f"K31_DSA_CHAIN: {len(chains)} DSA layers, steps of {', '.join(str(r) for r, _ in shapes)} rows "
            f"({shapes[0][1]} a conversation), the attention on {ATTN_SMS or 'all'} and the scorer on {SCORE_SMS or 'all'} "
            f"processors; built in {time.time() - t0:.1f} s")
    return len(chains)


def build(wrappers, shapes, not_for):
    """(the chains of the layers that can have one, the step shapes they take); not_for: the other layers -> why not."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import indexer as up
    take = []
    for w in wrappers:
        why = why_not(w)
        if why is None:
            take.append(w)
        else:
            not_for[w.mla_attn.layer_name] = why
    if not take:
        return [], shapes
    why = {s: up.supports(take[0].indexer, *s) for s in shapes}
    shapes = [s for s in shapes if why[s] is None]
    if not shapes:
        raise RuntimeError(f"no step that vLLM's fused indexer takes ({why})")
    dev, rows = take[0].indexer.k_cache.kv_cache.device, max(r for r, _ in shapes)
    setup(dev, rows, shapes)
    chains = []
    for w in take:
        lay(w.mla_attn)
        chains.append(Chain(w, shapes, rows, dev))
    warm(chains[0], shapes)
    return chains, shapes


def setup(dev, rows: int, shapes) -> None:
    """The streams and the buffers that every layer shares."""
    _S["streams"] = {n: torch.cuda.Stream(device=dev) for n in ("index", "gate")}
    _S["query"] = torch.zeros((rows, PAD, KVR + PE), dtype=torch.uint8, device=dev)      # (heads 96-127 stay zero)
    _S["ones"] = torch.ones(1, dtype=torch.int32, device=dev)                            # (MlaValue's lengths: live rows)
    _S["shapes"], _S["qs"] = frozenset(shapes), tuple(sorted({q for _, q in shapes}, reverse=True))


def warm(c: Chain, shapes) -> None:
    """Every kernel once, eagerly, on dummy rows that touch no cache slot (a kernel's first launch loads its module,
    which a CUDA graph capture does not allow)."""
    dev, m = c.kv8.device, types.SimpleNamespace(block_size=c.page)
    for T, q in shapes:
        one = lambda *s: torch.ones(s, dtype=torch.bfloat16, device=dev)      # noqa: E731
        dm = types.SimpleNamespace(seq_lens=torch.ones((T, 1), dtype=torch.int32, device=dev),
                                   block_table=torch.zeros((T, 1), dtype=torch.int32, device=dev))
        none = torch.full((T,), -1, dtype=torch.int64, device=dev)
        y = one(T, NP + 192)
        q8, hw = index_query(c, y, none)
        rows, valid = c.f.run(q8, hw, dm, torch.zeros((T // q, 1), dtype=torch.int32, device=dev), c.block_rows, T, q)
        latent = attention(c, query(c, y, none), rows, valid, m)
        value(c, latent, one(T, HEADS * V))
        c.qkvk(torch.zeros((T, c.qkvk.K), dtype=torch.bfloat16, device=dev))
    torch.cuda.synchronize()
    _S["query"].zero_()


# ---------------------------------------------------------------------------------------------------------------------
# the kernels of one call
# ---------------------------------------------------------------------------------------------------------------------

def index_query(c: Chain, y, islots):
    """The indexer's FP8 query [T, 32, 128] and head weights [T, 32] from qkvk's rows y, and the index keys at `islots`."""
    return dsaq.index(c.wq8, y[:, :NP], y[:, NP:NP + 160], c.w.q_a_layernorm.weight, c.nw, c.nb, c.ik8, islots, c.eps, c.eps_k)


def query(c: Chain, y, slots) -> torch.Tensor:
    """The attention's FP8 query [T, 128, 576] (heads 96-127 zero) from qkvk's rows y, and the MLA cache's rows at `slots`."""
    w, out = c.w, _S["query"]
    dsaq.query(c.qb8, y[:, :NP], w.q_a_layernorm.weight, w.kv_a_layernorm.weight, w.mla_attn.W_UK_T, out, c.kv8, slots, c.eps)
    return out[:y.shape[0]].view(FP8)


def attention(c: Chain, query_, rows, valid, m) -> torch.Tensor:
    """FlashInfer's sparse attention over the MLA cache's `rows` (counts `valid`), told of ATTN_SMS processors in a small
    step: it then takes blocks that share a processor -> the latent values [T, 128, 512]."""
    layer = c.w.mla_attn

    def call():
        return layer.impl._forward_mqa_kernel(query_, layer.kv_cache.view(FP8), rows, valid, layer=layer,
                                              block_size=m.block_size, is_decode=True)[0]
    if not ATTN_SMS or query_.shape[0] > ATTN_ROWS:
        return call()
    import flashinfer.mla._core as fd                      # (where vLLM's trtllm_batch_decode_with_kv_cache_mla lives)
    had = fd.get_device_sm_count
    fd.get_device_sm_count = lambda _dev: ATTN_SMS
    try:
        return call()
    finally:
        fd.get_device_sm_count = had


def value(c: Chain, latent, g) -> torch.Tensor:
    """vLLM's MlaValue: W_UV and the gate's sigmoid in one kernel -> [T, 12288]."""
    host, uv, T = _host(), c.w.mla_attn.W_UV, latent.shape[0]
    key = T, tuple(uv.stride())
    if key not in _S["value"]:
        import cutlass.cute as cute
        from cutlass.cute.runtime import make_fake_stream
        from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.mla.value import MlaValue
        rows = host.fake((T, HEADS * V), (HEADS * V, 1))
        with torch.accelerator.device_index(uv.device.index):
            _S["value"][key] = cute.compile(
                MlaValue(HEADS, T, T), host.fake((T, HEADS, KVR), (PAD * KVR, KVR, 1)),
                host.fake(tuple(uv.shape), tuple(uv.stride()), uv.dtype), rows, host.fake((1,), (1,), torch.int32, 4), rows,
                make_fake_stream())
    to, out = host.to_cute, torch.empty((T, HEADS * V), dtype=torch.bfloat16, device=latent.device)
    _S["value"][key](to(latent[:, :HEADS]), c.uv_c, to(g), to(_S["ones"], 4), to(out), host.stream(latent.device))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# a call
# ---------------------------------------------------------------------------------------------------------------------

def plan(w, fc, imeta, mslot, T: int):
    """(the layer's chain, the MLA metadata, the indexer's decode metadata, rows a conversation) when this call is a
    uniform decode step of a prepared shape on the caches the chain was built for; else None."""
    c, dm = getattr(w, "_k31_chain", None), getattr(imeta, "decode", None)
    if c is None or dm is None or imeta.num_prefills or imeta.num_decode_tokens != T:
        return None
    if getattr(dm, "global_seq_lens", None) is not None or not getattr(dm, "decode_is_uniform", True):
        return None
    q = next((q for q in _S["qs"] if imeta.num_decodes * q == T), 0)
    if (T, q) not in _S["shapes"] or dm.seq_lens.numel() != T:
        return None
    m = fc.attn_metadata.get(w.mla_attn.layer_name)
    if m is None or m.num_decode_tokens != T or m.num_actual_tokens != T or m.num_prefills or m.block_size != c.page or \
            getattr(m, "shardq", None) is not None:
        return None
    bt, s, i = m.block_table, mslot.flatten(), imeta.slot_mapping
    if bt.dtype != torch.int32 or bt.dim() != 2 or bt.stride(1) != 1 or bt.shape[0] < T // q:
        return None
    if s.dtype != torch.int64 or s.numel() < T or i.dtype != torch.int64 or i.numel() < T:
        return None
    if c.at != (w.mla_attn.kv_cache.data_ptr(), w.indexer.k_cache.kv_cache.data_ptr()):
        return None
    return c, m, dm, q


def forward(w, x, ready):
    """The attention of one DSA layer for this call, or None (dsa_fused's path)."""
    from . import dsa_fused
    if getattr(w, "_k31_chain", None) is None or dsa_fused._breakable():
        return None
    fc, imeta, mslot = ready
    got = plan(w, fc, imeta, mslot, x.shape[0])
    if got is None:
        key = x.shape[0], imeta.num_decodes
        if not imeta.num_prefills and key not in _S["said"]:
            _S["said"].add(key)
            _LOG(f"K31_DSA_CHAIN: a decode step of {key[0]} rows of {key[1]} conversations keeps dsa_fused's path")
        return None
    return run(w, x, imeta, mslot, *got)


def run(w, x, imeta, mslot, c: Chain, m, dm, q: int) -> torch.Tensor:
    T, main, sx, sg = x.shape[0], torch.cuda.current_stream(), _S["streams"]["index"], _S["streams"]["gate"]
    g_fwd = getattr(w.g_proj, "_k31_orig_fwd", None) or w.g_proj.forward        # (hook.py's K31_GATE_SIDE wraps it)
    c8 = getattr(w.g_proj, "_k31_c8", None)                # (fp6.py's fp8c)

    def mark(s):
        e = torch.cuda.Event()
        e.record(s)
        return e

    # (whatever two streams touch is held until the main stream has waited for both: x, y, xq, q8, hw, g)
    xq = None
    if c8 is not None:                                     # g_proj's input in FP8, beside qkv_a
        from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8
        sg.wait_stream(main)
        with torch.cuda.stream(sg):
            xq = per_token_group_quant_fp8(x, 128, column_major_scales=True, use_ue8m0=False)
    y = c.qkvk(x)                                          # [T, q_a 1536 | kv_a 512 | k_pe 64 | wk 128 | wv 32 | 32]
    sx.wait_stream(main)
    with torch.cuda.stream(sx):                            # the index branch: the rows of the MLA cache each query row reads
        q8, hw = index_query(c, y, imeta.slot_mapping)
        rows, valid = c.f.run(q8, hw, dm, m.block_table, c.block_rows, T, q)
        ev_i = mark(sx)
    query_ = query(c, y, mslot.flatten())                  # the query branch
    sg.wait_stream(main)
    with torch.cuda.stream(sg):
        if xq is not None:
            g = torch.empty((T, HEADS * V), dtype=torch.bfloat16, device=x.device)
            torch.ops._C.cutlass_scaled_mm(g, xq[0], c8[0].t(), xq[1], c8[1].t(), None)
        else:
            g = g_fwd(x)[0]
        ev_g = mark(sg)
    g.record_stream(main)
    main.wait_event(ev_i)
    latent = attention(c, query_, rows, valid, m)
    main.wait_event(ev_g)
    return w.o_proj(value(c, latent, g))[0]
