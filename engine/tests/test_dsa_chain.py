"""K31_DSA_CHAIN (k31_engine/dsachain.py, docs/decode-kernels.md) on one GB300, at Kimi K3.1's shapes (96 heads, rows of 1 to 4
conversations with 4 drafts): the DSA layers' decode attention as dsa_fused runs it and as two branches, on stand-in layers
with the engine's own kernels (the int8 GEMVs, CUTLASS's FP8 gate, DeepGEMM's wq, vLLM's norms, FlashInfer's sparse
attention) and random weights. No model, no server.
   engine/tests/run_unit.sh dsachain test_dsa_chain.py [SECTIONS="q same graph pad speed"] [SHAPES="5x5 10x5 20x5"]
       (about 4 minutes; ~6 GB of HBM; engine/band built)
   ... SECTIONS="same speed" SHAPES=5x5 MAXCTX=1048576 SAME="20000 262100 1048500" CTXS="100000 262100 1048500"
       (contexts up to a million tokens, as with CONTEXT=1M: about 2 minutes; ~8 GB of HBM)
Sections:
  q      the two query kernels against the kernels they replace: the attention's query, the indexer's query and its head
         weights, the new rows of both caches
  same   one step at contexts of 700, 1,500, 6,000 and 20,000 tokens against dsa_fused's path: the output (up to 2,048
         tokens, where every position is selected), the selected positions they have in common beyond, the caches' new rows;
         and two runs of the chain, bit for bit
  graph  captured in a CUDA graph and replayed on other inputs: bit for bit the eager run's
  pad    a graph of 4 conversations replayed with 3 (vLLM pads the step: no keys, no cache slots in the last rows): the first
         15 rows as before, bit for bit
  speed  graphs of 24 attentions (x -> ... -> o_proj's output) over 6 layers' own weights: us per attention
In dsa_fused's path vLLM's scores and top-k are its own fused indexer's here (the same positions but for ties), which is
faster than what 1.13 runs: the gain in the engine is at least the one printed.
Output: PASS / FAIL lines, "DSACHAIN ..." lines with the numbers, and "DSA CHAIN: ALL PASS" or "FAILED: ..."."""
import os
import statistics
import sys
import time
import traceback
import types

for _k, _v in (("K31_PDL", "1"), ("K31_I8_PDL", "1"), ("K31_DSA_WKV_EARLY", "1"), ("K31_DSA_CHAIN", "1"), ("K31_I8_BIG_M", "64")):
    os.environ.setdefault(_k, _v)                              # (K31_I8_BIG_M: eager calls of 20 rows on the graphs' kernel)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

import vllm._C_stable_libtorch  # noqa: E402,F401  (torch.ops._C)
from vllm import _custom_ops as ops  # noqa: E402
import vllm.forward_context as vfc  # noqa: E402
from vllm.model_executor.layers.quantization.utils import fp8_utils  # noqa: E402
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import indexer as up  # noqa: E402
from vllm.utils import deep_gemm as dgw  # noqa: E402
from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as fis  # noqa: E402
from vllm.v1.attention.backends.mla import index_group as ixg  # noqa: E402

from k31_engine import dsa_fused as F  # noqa: E402
from k31_engine import dsachain as C  # noqa: E402
from k31_engine import w8i  # noqa: E402

dev = torch.device("cuda", torch.cuda.current_device())
bf16, FP8 = torch.bfloat16, torch.float8_e4m3fn
SHAPES = [tuple(int(v) for v in x.split("x")) for x in (os.environ.get("SHAPES") or "5x5 10x5 20x5").split()]
T, Q = SHAPES[0]
MAXR = max(t for t, _ in SHAPES)
HID, QR, KVR, PE, NH, QK = 7168, 1536, 512, 64, 96, 192
NP = QR + KVR + PE
NL, PAGE = 6, 16384
PAGES = int(os.environ.get("MAXCTX") or 8 * PAGE) // PAGE    # (the longest context, in pages of the MLA cache: 8 to 64)
BLOCKS, USED = (40, (37, 12, 5, 30, 21, 8, 2, 33)) if PAGES == 8 else (70, tuple((i * 37 + 11) % 67 for i in range(PAGES)))
TOPK, MAXLEN, CTXMAX = 2048, max(262144, PAGES * PAGE), PAGES * PAGE
SECTIONS = (os.environ.get("SECTIONS") or "q same graph pad speed").split()
CALLS = 24
CTXS = tuple(int(v) for v in (os.environ.get("CTXS") or "1500 20000 100000").split())
SAME = tuple(int(v) for v in (os.environ.get("SAME") or "700 1500 6000 20000").split())
fails = []
gen = torch.Generator(device=dev).manual_seed(1221)


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def say(msg):
    print(f"DSACHAIN {msg}", flush=True)


def randn(*s):
    return torch.randn(*s, device=dev, generator=gen)


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


# ---------------------------------------------------------------------------------------------------------------------
# stand-ins
# ---------------------------------------------------------------------------------------------------------------------

class Lin:
    """A linear: __call__(x) -> (y, None); _k31_orig_fwd is the bare one (as hook.py's gate fork leaves it)."""

    def __init__(self, fn):
        self._k31_orig_fwd = lambda x: (fn(x), None)
        self.forward = self._k31_orig_fwd

    def __call__(self, x):
        return self.forward(x)


def int8(n, k):
    return w8i.I8W((randn(n, k) * k ** -0.5).to(bf16))


def fp8_cutlass(n, k):
    """fp6.py's fp8c (the output gate): (the call, its _k31_c8)."""
    wb = (randn(n, k) * k ** -0.5).view(n // 128, 128, k // 128, 128)
    sw = (wb.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)
    wq = (wb / sw[:, None, :, None]).clamp(-448.0, 448.0).to(FP8).view(n, k).contiguous()
    sw = sw.contiguous()

    def fn(x):
        xq, sx = fp8_utils.per_token_group_quant_fp8(x, 128, column_major_scales=True, use_ue8m0=False)
        return ops.cutlass_scaled_mm(xq, wq.t(), sx, sw.t(), bf16)
    return fn, (wq, sw, n)


def fp8_deepgemm(w):
    """vLLM's online FP8 block linear (wq): packed UE8M0 activation scales, DeepGEMM's FP8 GEMM."""
    q, s = dgw.per_block_cast_to_fp8(w, block_size=[128, 128], use_ue8m0=False)
    q, s = fp8_utils.deepgemm_post_process_fp8_weight_block(wq=q, ws=s, quant_block_shape=(128, 128), use_e8m0=True)

    def fn(x):
        xq, sx = fp8_utils.per_token_group_quant_fp8_packed_for_deepgemm(x, 128, use_ue8m0=True)
        y = torch.empty((x.shape[0], w.shape[0]), dtype=bf16, device=dev)
        dgw.fp8_gemm_nt((xq, sx), (q, s), y, is_deep_gemm_e8m0_used=True)
        return y
    return fn


class Norm:
    def __init__(self, n):
        self.weight = torch.nn.Parameter((1 + 0.1 * randn(n)).to(bf16), requires_grad=False)
        self.variance_epsilon = 1e-5

    def __call__(self, x):
        y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        torch.ops._C.rms_norm(y, x, self.weight, self.variance_epsilon)
        return y


SIDE = torch.cuda.Stream(device=dev)


class Gate(Lin):
    """g_proj: forked by q_b (hook.py's K31_GATE_SIDE=2, up to 16 rows) in dsa_fused's path, joined where the wrapper asks
    for it."""

    def __init__(self, fn):
        super().__init__(fn)
        self.pre = None

    def __call__(self, x):
        if self.pre is not None:
            (g, e), self.pre = self.pre, None
            torch.cuda.current_stream().wait_event(e)
            return g, None
        return self._k31_orig_fwd(x)


class QB(Lin):
    def __init__(self, fn, gate):
        super().__init__(fn)
        self.gate, self.x0 = gate, None

    def __call__(self, x):
        y = self._k31_orig_fwd(x)
        if x.shape[0] > 16:
            return y
        SIDE.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(SIDE):
            g = self.gate._k31_orig_fwd(self.x0)[0]
            e = torch.cuda.Event()
            e.record(SIDE)
        self.gate.pre = (g, e)
        return y


POOL = torch.zeros(BLOCKS * NL * PAGE * 708, dtype=torch.uint8, device=dev)     # [block][layer][token][576 | 132]
ROWB = NL * PAGE * 708
TOPKBUF = torch.full((max(32, MAXR), TOPK), -1, dtype=torch.int32, device=dev)
fis._reserve_kv_counters(dev, 32, 128)


class MLA:
    """The MLAAttention stand-in: dsa_fused's forward_impl on FlashInfer's own impl class."""

    def __init__(self, i):
        self.layer_name = f"l{i}.attn"
        self.num_heads, self.qk_nope_head_dim, self.qk_rope_head_dim = NH, 128, 64
        self.kv_lora_rank, self.v_head_dim = KVR, 128
        self.use_shardq = False
        self._q_scale_float = self._k_scale_float = 1.0
        self._k31_kv_skip = None
        kvb = (randn(KVR, NH, 256) * KVR ** -0.5).to(bf16)     # kv_b_proj's weight [512][head][256], as vLLM views it
        uk, uv = kvb.split([128, 128], dim=-1)                 # (read out of the FP8 linear: split_kv_b_proj)
        self.W_UK_T = torch.nn.Parameter(uk.permute(1, 2, 0), requires_grad=False)
        self.W_UV = torch.nn.Parameter(uv.transpose(0, 1), requires_grad=False)
        self.kv_cache = POOL[i * PAGE * 576:].as_strided((BLOCKS, PAGE, 576), (ROWB, 576, 1))
        impl = object.__new__(fis.FlashInferMLASparseImpl)
        impl.__dict__.update(use_prims_ts=False, _workspace_buffer=None, bmm1_scale=None, bmm2_scale=None,
                             scale=192 ** -0.5, kv_cache_dtype="fp8", need_to_return_lse_for_decode=False,
                             is_nope_mla=False, qk_nope_head_dim=128, kv_lora_rank=KVR, qk_rope_head_dim=64,
                             num_heads=NH, _indexer=None, _topk_indices_buffer=TOPKBUF, dcp_world_size=1)
        impl.index_group, impl.index_group_index = ixg.SparseMLAIndexGroupBuilder(TOPKBUF, 32).register_layer(True)
        self.impl = impl

    def _v_up_proj(self, x, out):
        x = x.view(-1, NH, KVR).transpose(0, 1)
        torch.bmm(x, self.W_UV, out=out.view(-1, NH, 128).transpose(0, 1))

    def __call__(self, q, kv_c_normed, k_pe, output_shape=None):
        out = torch.empty(output_shape, dtype=q.dtype, device=q.device)
        F._forward_impl(self, q, kv_c_normed, k_pe, self.kv_cache, FC.attn_metadata[self.layer_name], out)
        return out


class Indexer:
    """KimiK3DSAIndexer's stand-in; score() puts the selected positions of a decode step into the model's top-k buffer."""

    def __init__(self, i):
        wq, wkv = (randn(4096, QR) * QR ** -0.5).to(bf16), (randn(160, HID) * HID ** -0.5).to(bf16)
        self.wq_index, self.wkv_index = Lin(fp8_deepgemm(wq)), Lin(lambda x: torch.nn.functional.linear(x, wkv))
        self.wq_index._k31_wq8, self.wkv_index.weight = w8i.I8W(wq), wkv         # (fp6.py makes the first at load)
        self.k_index_norm = types.SimpleNamespace(weight=torch.nn.Parameter(1 + 0.1 * randn(128), requires_grad=False),
                                                  bias=torch.nn.Parameter(0.1 * randn(128), requires_grad=False), eps=1e-5)
        self.index_softmax_scale, self.indexer_weight_scale, self.padded_index_num_heads = 128 ** -0.5, 32 ** -0.5, 32
        self.index_num_heads, self.index_head_dim, self.topk_tokens, self.max_model_len, self.dcp_world_size = 32, 128, TOPK, MAXLEN, 1
        self.topk_indices_buffer, self.use_fp4_cache = TOPKBUF, False
        cache = torch.zeros((CTXMAX // 64 + 1, 64, 132), dtype=torch.uint8, device=dev)
        self.k_cache = types.SimpleNamespace(kv_cache=cache, prefix=f"l{i}.index")
        self.stock = None

    def score(self, hidden, index_q, index_weights, _):
        dm = FC.attn_metadata[self.k_cache.prefix].decode
        q8, hw = F._PEND["q"][2:4]
        self.stock.run(q8, hw, dm, dm.block_table[::Q], 64, T, Q)


class Wrapper:
    """MultiHeadLatentAttentionWrapper's stand-in for one DSA layer."""

    def __init__(self, i):
        self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim = QR, KVR, PE
        self.num_heads, self.qk_head_dim, self.v_head_dim = NH, QK, 128
        qkv = int8(NP, HID)
        self.fused_qkv_a_proj = Lin(qkv)
        self.fused_qkv_a_proj._k31_i8 = (qkv, NP)
        self.q_a_layernorm, self.kv_a_layernorm = Norm(QR), Norm(KVR)
        g, c8 = fp8_cutlass(NH * 128, HID)
        self.g_proj = Gate(g)
        self.g_proj._k31_c8 = c8
        qb = int8(NH * QK, QR)
        self.q_b_proj = QB(qb, self.g_proj)
        self.q_b_proj._k31_i8 = (qb, NH * QK)
        self.o_proj = Lin(int8(HID, NH * 128))
        self.indexer, self.mla_attn = Indexer(i), MLA(i)


def fill(w):
    """Random cache contents: FP8 values of about unit size; the index keys' scales 1."""
    kv = w.mla_attn.kv_cache
    for b in USED:
        kv[b] = (randn(PAGE, 576) * 0.8).to(FP8).view(torch.uint8)
    ic = w.indexer.k_cache.kv_cache
    n = ic.shape[0]
    words = ic.view(torch.int32).view(n, 64 * 33)
    words[:, :64 * 32] = (randn(n, 64, 128) * 2).to(FP8).view(torch.uint8).view(n, 8192).view(torch.int32)
    words[:, 64 * 32:] = 0x7F7F7F7F


FC = types.SimpleNamespace(attn_metadata={}, slot_mapping={})
vfc.get_forward_context = lambda: FC
ixg.in_piecewise_cudagraph = lambda: False
F._breakable = lambda: False
META = {}


def context(ctx):
    """The metadata of T / Q requests whose last row sees ctx tokens (request r: 7 r fewer): a request's rows are its last Q
    tokens. The requests have their own pages in both caches (up to CTXMAX / requests tokens; beyond, they share them)."""
    if (ctx, T, Q) not in META:
        n, npage = T // Q, CTXMAX // 64
        perm = torch.randperm(npage, generator=gen, device=dev).to(torch.int32)
        seq, itab, islot, btab, mslot = [], [], [], [], []
        for r in range(n):
            end = ctx - 7 * r
            pages = perm.roll(-r * (npage // n))
            blocks = torch.tensor(list(USED), dtype=torch.int32, device=dev).roll(-r * (len(USED) // n))
            pos = torch.arange(end - Q, end, device=dev)
            seq.append(torch.arange(end - Q + 1, end + 1, dtype=torch.int32, device=dev))
            itab.append(pages.view(1, npage).expand(Q, npage))
            islot.append(pages[pos // 64].long() * 64 + pos % 64)
            btab.append(blocks)
            mslot.append(blocks[pos // PAGE].long() * PAGE + pos % PAGE)
        dm = types.SimpleNamespace(seq_lens=torch.cat(seq).view(T, 1), block_table=torch.cat(itab).contiguous(),
                                   decode_is_uniform=True)
        im = types.SimpleNamespace(num_prefills=0, num_decodes=n, num_decode_tokens=T, decode=dm, slot_mapping=torch.cat(islot))
        mm = types.SimpleNamespace(num_prefills=0, num_decodes=n, num_decode_tokens=T, num_actual_tokens=T,
                                   block_size=PAGE, block_table=torch.stack(btab), shardq=None,
                                   req_id_per_token=torch.arange(n, dtype=torch.int32, device=dev).repeat_interleave(Q))
        META[ctx, T, Q] = (im, mm, torch.cat(mslot))
    return META[ctx, T, Q]


def shape(t, q):
    """The calls from here on: t rows, q of each request."""
    global T, Q, X
    T, Q = t, q
    X = (0.5 * randn(T, HID)).to(bf16)


def use(ctx):
    """Every layer's metadata at this context."""
    im, mm, mslot = context(ctx)
    for w in WS:
        FC.attn_metadata[w.indexer.k_cache.prefix] = im
        FC.attn_metadata[w.mla_attn.layer_name] = mm
        FC.slot_mapping[w.mla_attn.layer_name] = mslot
    return im, mm, mslot


def today(w, x, ctx):
    """dsa_fused's path (the profile's settings of 1.13)."""
    im, mm, mslot = context(ctx)
    w.q_b_proj.x0 = x
    C.ON = False
    try:
        return F._fused_forward(w, None, x, (FC, im, mslot))
    finally:
        C.ON = True


def chain(w, x, ctx):
    im, mm, mslot = context(ctx)
    y = C.forward(w, x, (FC, im, mslot))
    assert y is not None, "the chain does not take the step"
    return y


ARMS = {"today": today, "chain": chain}
t0 = time.time()
WS = [Wrapper(i) for i in range(NL)]
for _w in WS:
    fill(_w)
F.install_hooks()
F._STATE["mx"], F._STATE["lut"] = True, F.sigmoid_table(dev)
_every = {(5 * n, 5) for n in range(1, 5)} | set(SHAPES)
for _w in WS:
    _w.indexer.stock = up.FusedIndexer(_w.indexer, _every, dev, max(MAXR, 20), hold=_every, page=64)
    _w.indexer.stock.write_ids(TOPKBUF)
_m0 = torch.cuda.memory_allocated()
_n = C.prepare(WS, 4, 4, say)
check("every layer has a chain; W_UK and W_UV laid out for the kernels", _n == NL and all(C._laid(_w.mla_attn) for _w in WS))
shape(*SHAPES[0])
say(f"built in {time.time() - t0:.0f} s, {torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB; the chains added "
    f"{(torch.cuda.memory_allocated() - _m0) / 2 ** 20 / NL:.1f} MiB a layer (and 6.0 for wq's int8 copy)")


# ---------------------------------------------------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------------------------------------------------

def rows_of(w, ctx):
    """The cache rows this context's new tokens write: (MLA [T, 576], index keys [T, 128], index scales [T, 4])."""
    im, mm, mslot = context(ctx)
    kv, ic = w.mla_attn.kv_cache, w.indexer.k_cache.kv_cache
    m = torch.stack([kv[int(s) // PAGE, int(s) % PAGE] for s in mslot])
    k, sc = [], []
    for s in im.slot_mapping.tolist():
        page, o = ic[s // 64].reshape(-1), s % 64
        k.append(page[o * 128:(o + 1) * 128])
        sc.append(page[8192 + o * 4:8192 + o * 4 + 4])
    return m.clone(), torch.stack(k).clone(), torch.stack(sc).clone()


def clear_rows(w, ctx):
    """Stale rows must not pass for new ones."""
    im, mm, mslot = context(ctx)
    for s in mslot.tolist():
        w.mla_attn.kv_cache[s // PAGE, s % PAGE] = 0
    for s in im.slot_mapping.tolist():
        w.indexer.k_cache.kv_cache[s // 64].view(-1)[(s % 64) * 128:(s % 64 + 1) * 128] = 0


def keys(k, s):
    """The index keys' values: FP8 codes x 2^(scale byte - 127)."""
    return k.view(FP8).float() * torch.exp2(s[:, :1].float() - 127)


def differ(a, b):
    return 100 * float((a.view(torch.uint8) != b.view(torch.uint8)).float().mean())


def section_q():
    for t, q in SHAPES:
        shape(t, q)
        for ctx in (1500, 6000):
            im, mm, mslot = use(ctx)
            w = WS[3]
            c, ix = w._k31_chain, w.indexer
            x = (0.5 * randn(T, HID)).to(bf16)
            y = c.qkvk(x)
            own = w.fused_qkv_a_proj(x)[0]
            check(f"{T} rows, {ctx} tokens: qkv_a's rows from the joint weight, wkv's in int8", rel(y[:, :NP], own) < 5e-3
                  and rel(y[:, NP:NP + 160], ix.wkv_index(x)[0]) < 0.03 and int(y[:, NP + 160:].count_nonzero()) == 0,
                  f"relative {rel(y[:, :NP], own):.1e}, {rel(y[:, NP:NP + 160], ix.wkv_index(x)[0]):.1e}")
            # the kernels that 1.13 runs, on the same rows: norms, q_b, W_UK, the FP8 query, wq (in int8), the prologue
            p, wkv, norm = y[:, :NP].contiguous(), y[:, NP:NP + 160].contiguous(), ix.k_index_norm
            qc, kvn = w.q_a_layernorm(p[:, :QR].contiguous()), w.kv_a_layernorm(p[:, QR:QR + KVR].contiguous())
            qrows = w.q_b_proj._k31_orig_fwd(qc)[0].view(T, NH, QK)
            cat = qrows.new_empty((T, NH, KVR + PE))
            torch.bmm(qrows[..., :128].transpose(0, 1), w.mla_attn.W_UK_T, out=cat[..., :KVR].transpose(0, 1))
            q_ref = F.qpad(cat, qrows[..., 128:], KVR, 128).clone()
            iq = c.wq8(qc).view(T, 32, 128)
            q8r, hwr = F.prologue(wkv[:, :128], norm.weight, norm.bias, norm.eps, im.slot_mapping, ix.k_cache.kv_cache, TOPKBUF,
                                  iq, wkv[:, 128:], 2.0 ** -6, 32, True, kvn, p[:, QR + KVR:], mslot, w.mla_attn.kv_cache)
            torch.cuda.synchronize()
            mr, kr, sr = rows_of(w, ctx)
            clear_rows(w, ctx)
            C._S["query"].zero_()
            q8, hw = C.index_query(c, y, im.slot_mapping)
            query = C.query(c, y, mslot).clone()
            torch.cuda.synchronize()
            m, k, s = rows_of(w, ctx)
            bad = [differ(query[:, :NH], q_ref[:, :NH]), differ(m, mr), differ(q8, q8r), differ(k, kr)]
            check(f"{T} rows, {ctx} tokens: the attention's query, the MLA cache's rows", bad[0] < 1 and bad[1] < 1
                  and rel(query[:, :NH].float(), q_ref[:, :NH].float()) < 1e-2 and int(query[:, NH:].view(torch.uint8).max()) == 0,
                  f"bytes differing {bad[0]:.4f}% and {bad[1]:.4f}%")
            check(f"{T} rows, {ctx} tokens: the indexer's query, its head weights, the index keys", bad[2] < 1 and bad[3] < 1
                  and rel(hw, hwr) < 1e-2 and torch.equal(s, sr), f"bytes differing {bad[2]:.4f}% and {bad[3]:.4f}%, head weights "
                  f"relative {rel(hw, hwr):.1e}")


def section_same():
    for t, q in SHAPES:
        shape(t, q)
        for ctx in SAME:
            im, mm, mslot = use(ctx)
            w, x = WS[1], (0.5 * randn(T, HID)).to(bf16)
            ref = today(w, x, ctx).clone()
            torch.cuda.synchronize()
            ids, (mr, kr, sr) = TOPKBUF[:T].clone(), rows_of(w, ctx)
            clear_rows(w, ctx)
            y = chain(w, x, ctx).clone()
            torch.cuda.synchronize()
            c = w._k31_chain
            got, cnt, (m, k, s) = c.f.out[:T].clone(), c.f.valid[:T].clone(), rows_of(w, ctx)
            y2 = chain(w, x, ctx)
            torch.cuda.synchronize()
            check(f"{T} rows, {ctx} tokens: the same bits twice", torch.equal(y, y2))
            ends = im.decode.seq_lens.view(-1)
            check("  the counts of selected positions", torch.equal(cnt.long(), ends.clamp_max(TOPK).long()), str(cnt.tolist()[:8]))
            share = []
            for r in range(T):                                 # (dsa_fused's positions as rows of the MLA cache)
                i = ids[r][ids[r] >= 0].long()
                phys = mm.block_table[r // Q][i // PAGE].long() * c.block_rows + i % PAGE
                share.append(int(torch.isin(got[r][:int(cnt[r])].long(), phys).sum()) / int(cnt[r]))   # (a float32 mean of ones can read 0.99999994)
            near = rel(y, ref)
            if ctx <= TOPK:
                check("  every position selected, the output", min(share) == 1.0 and near < 0.05, f"relative difference {near:.1e}")
            else:
                check("  the positions selected alike", min(share) > 0.85, f"{100 * min(share):.1f}% to {100 * max(share):.1f}% a row "
                      f"(random keys; wq in int8 against FP8); output relative {near:.1e}")
            check("  the caches' new rows", differ(m, mr) < 2 and rel(keys(k, s), keys(kr, sr)) < 0.05,
                  f"MLA bytes differing {differ(m, mr):.3f}%, index keys relative {rel(keys(k, s), keys(kr, sr)):.1e}")


def section_graph():
    ctx = 6000
    for t, q in SHAPES:
        shape(t, q)
        use(ctx)
        for name, fn in ARMS.items():
            w, buf = WS[2], X.clone()
            fn(w, buf, ctx)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = fn(w, buf, ctx)
            same = 0
            for _ in range(4):
                x = (0.5 * randn(T, HID)).to(bf16)
                buf.copy_(x)
                g.replay()
                torch.cuda.synchronize()
                a = out.clone()
                b = fn(w, x, ctx)
                torch.cuda.synchronize()
                same += torch.equal(a, b)
            if name == "chain":
                check(f"{T} rows: a graph's replays are the eager run's, bit for bit", same == 4, f"{same} of 4")
            else:                                              # (cuBLAS chooses its kernels there: for comparison only)
                say(f"{T} rows, dsa_fused's path: {same} of 4 replays are the eager run's, bit for bit")


def section_pad():
    ctx = 6000
    for t, q in SHAPES:
        if t // q < 2:
            continue
        shape(t, q)
        im, mm, mslot = use(ctx)
        w, buf, live = WS[4], X.clone(), T - Q
        chain(w, buf, ctx)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = chain(w, buf, ctx)
        g.replay()
        torch.cuda.synchronize()
        ref = out.clone()
        kept = [v.clone() for v in (im.decode.seq_lens, im.slot_mapping, mslot)]
        im.decode.seq_lens[live:] = 0
        im.slot_mapping[live:] = -1
        mslot[live:] = -1
        g.replay()
        torch.cuda.synchronize()
        a, cnt = out.clone(), w._k31_chain.f.valid[:T].tolist()
        for v, was in zip((im.decode.seq_lens, im.slot_mapping, mslot), kept):
            v.copy_(was)
        check(f"a graph of {T} rows with the last {Q} empty: the first {live} as before, bit for bit", torch.equal(a[:live], ref[:live])
              and set(cnt[live:]) == {0}, f"counts {cnt}; the empty rows finite: {bool(torch.isfinite(a[live:].float()).all())}")


def capture(fn, ctx):
    use(ctx)

    def body():
        for i in range(CALLS):
            fn(WS[i % NL], X, ctx)
    body()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    return g


def timed(g, reps=25):
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0 / CALLS)
    return statistics.median(ts)


def section_speed():
    for t, q in SHAPES:
        shape(t, q)
        for ctx in CTXS:
            gs = {n: capture(fn, ctx) for n, fn in ARMS.items()}
            res = {n: [] for n in gs}
            for _ in range(3):
                for n, g in gs.items():
                    res[n].append(timed(g))
            a, b = (statistics.median(res[n]) for n in ("today", "chain"))
            say(f"{T} rows, {ctx} tokens: {b:.1f} us per attention against {a:.1f}: {b - a:+.1f} ({24 * (b - a) / 1000:+.2f} ms over the 24 "
                f"layers)")
            del gs


for sec in SECTIONS:
    try:
        globals()[f"section_{sec}"]()
    except Exception as _e:  # noqa: BLE001
        traceback.print_exc()
        check(f"section {sec}", False, f"{type(_e).__name__}: {str(_e)[:300]}")
    print(f"-- {sec} done at {time.time() - t0:.0f} s; GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
print("DSA CHAIN: " + ("ALL PASS" if not fails else "FAILED: " + ", ".join(fails)), flush=True)
sys.exit(1 if fails else 0)
