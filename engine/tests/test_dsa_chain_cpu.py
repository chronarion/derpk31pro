"""K31_DSA_CHAIN's wiring (k31_engine/dsachain.py, dsaq.py) without a GPU, on stand-ins for the streams, the kernels and a DSA
layer: (1) the argument structures have the sizes the built library reports (skipped in a tree without
engine/band/libdsaq.so); (2) the weights: lay() keeps every value of W_UK and W_UV and gives the kernels' layout, qkvk() is
qkv_a's own int8 rows, then the index key projection's, then zeros, and qkv_a itself reads the same values afterwards; (3)
why_not(): the served layer is taken and each thing the kernels do not read is named; (4) plan(): a uniform decode step of
a prepared shape is taken, every other call is not; (5) run(): the index branch starts behind qkv_a on its own stream,
g_proj behind the query kernel on another, the attention waits for the first, W_UV with the gate for the second, o_proj is
last; calls of more than 8 rows are launches of 8, 8 and the rest at the right addresses; FlashInfer is told of 56
processors in small steps only; (6) prepare(): refused layers and failures keep dsa_fused's path, with a line; (7)
dsa_fused asks the chain first and the hook builds it before graph capture, or says why not; (8) the loader makes the int8
copy of wq; (9) vLLM's own classes have the
names and arguments used here.
   python3 tests/test_dsa_chain_cpu.py      (in the image; "DSA CHAIN CPU: ALL PASS")"""
import contextlib
import ctypes
import inspect
import os
import sys
import types

os.environ["K31_DSA_CHAIN"] = "1"
os.environ.setdefault("TRITON_INTERPRET", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import torch  # noqa: E402

import flashinfer.mla._core as fd  # noqa: E402
from vllm.model_executor.layers.quantization.utils import fp8_utils  # noqa: E402
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl import dsa as dsa_pkg  # noqa: E402
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import indexer as real_up  # noqa: E402
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.mla import value as mv  # noqa: E402
from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as fis  # noqa: E402

from k31_engine import dsa_fused as F  # noqa: E402
from k31_engine import dsachain as C  # noqa: E402
from k31_engine import dsaq as Q  # noqa: E402
from k31_engine import hook as H  # noqa: E402
from k31_engine import w8i  # noqa: E402

fails, bf16, log = [], torch.bfloat16, []
torch.manual_seed(20)


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


# ---- 1. the built library's structures
so = os.path.join(HERE, "..", "band", "libdsaq.so")
if os.path.exists(so):
    lib = ctypes.CDLL(so)
    got = [lib.dsaq_qry_size(), lib.dsaq_idx_size()]
    check("the built library's argument sizes are this module's", got == [ctypes.sizeof(Q._Qry), ctypes.sizeof(Q._Idx)], str(got))
else:
    print("SKIP the built library (run build.sh first)")


# ---- the stand-ins: streams that log what they do
class Stream:
    def __init__(self, name="?", **_):
        self.name, self.cuda_stream = name, 0

    def wait_stream(self, s):
        log.append((self.name, "behind", s.name))

    def wait_event(self, e):
        log.append((self.name, "waits", e.what))


class Event:
    def record(self, s):
        self.what = f"{s.name}: {[k for n, k, *_ in log if n == s.name and k not in ('behind', 'waits')][-1]}"


MAIN = Stream("main")
CUR = [MAIN]


@contextlib.contextmanager
def on(s):
    CUR.append(s)
    try:
        yield
    finally:
        CUR.pop()


_n = iter(("index", "gate") * 20)
torch.cuda.Stream = lambda **k: Stream(next(_n))
torch.cuda.Event, torch.cuda.stream, torch.cuda.current_stream = Event, on, lambda *a, **k: CUR[-1]
torch.cuda.synchronize = lambda *a, **k: None
torch.Tensor.record_stream = lambda self, s: None
fd.get_device_sm_count = lambda _d: 152


class Lib:
    """The library's two entry points: every launch's stream and arguments."""

    def __init__(self):
        self.calls, self.slots = [], []

    def _take(self, kind, cls, args):
        a = cls.from_buffer_copy(ctypes.cast(args, ctypes.POINTER(cls)).contents)
        self.calls.append((kind, a))
        self.slots += (ctypes.c_longlong * a.T).from_address(a.slots)[:]
        log.append((CUR[-1].name, kind))
        return 0

    def dsaq_query(self, stream, args, pdl):
        return self._take("query", Q._Qry, args)

    def dsaq_index(self, stream, args, pdl):
        return self._take("index", Q._Idx, args)


Q._S["lib"] = L = Lib()
HID, PAGE, BLOCKS = 256, 1024, 3


def i8(n, k, full=False):
    """An int8 weight of these shapes (full: quantized from random values; else memory that nothing reads here)."""
    if full:
        return w8i.I8W((torch.randn(n, k) * k ** -0.5).to(bf16))
    m = object.__new__(w8i.I8W)
    m.N, m.K, m.spw, m.rows, m.q, m.s = n, k, 4, 32, torch.empty(n * k, dtype=torch.uint8), torch.empty(n)
    return m


class Lin:
    def __init__(self, name, out, inner=None):
        self.name, self.out = name, out
        if inner is not None:
            self._k31_i8 = (inner, out)

    def forward(self, x):
        log.append((CUR[-1].name, self.name))
        return torch.empty((x.shape[0], self.out), dtype=bf16), None

    __call__ = forward


class Impl:
    sms = []

    def _forward_mqa_kernel(self, query, kv, rows, valid, layer=None, block_size=0, is_decode=False):
        import flashinfer.mla._core as fd
        Impl.sms.append(fd.get_device_sm_count(0))
        Impl.args = query, kv, rows, valid, layer, block_size, is_decode
        log.append((CUR[-1].name, "attention"))
        return torch.empty((query.shape[0], 128, 512), dtype=bf16), None


def norm(n, dtype=bf16):
    return types.SimpleNamespace(weight=torch.ones(n, dtype=dtype), bias=torch.zeros(n, dtype=dtype), variance_epsilon=1e-5, eps=1e-6)


KVB = (torch.randn(512, 96, 256) * 0.05).to(bf16)


def layer(i=0, full=False):
    """A DSA layer's stand-in: the MultiHeadLatentAttentionWrapper with its indexer and its MLA attention."""
    uk, uv = KVB.clone().split([128, 128], dim=-1)            # (as vLLM views kv_b_proj's rows)
    mla = types.SimpleNamespace(W_UK_T=torch.nn.Parameter(uk.permute(1, 2, 0), requires_grad=False),
                                W_UV=torch.nn.Parameter(uv.transpose(0, 1), requires_grad=False),
                                kv_cache=torch.zeros((BLOCKS, PAGE, 576), dtype=torch.uint8), layer_name=f"layers.{i}.attn", impl=Impl())
    wkv = (torch.randn(160, HID) * HID ** -0.5).to(bf16)
    ix = types.SimpleNamespace(wq_index=types.SimpleNamespace(_k31_wq8=i8(4096, 1536)), wkv_index=types.SimpleNamespace(weight=wkv),
                               k_index_norm=norm(128, torch.float32), padded_index_num_heads=32, index_softmax_scale=128 ** -0.5,
                               indexer_weight_scale=32 ** -0.5, use_fp4_cache=False,
                               k_cache=types.SimpleNamespace(kv_cache=torch.zeros((BLOCKS * PAGE // 64, 64, 132), dtype=torch.uint8), prefix=f"l{i}.ix"))
    return types.SimpleNamespace(q_lora_rank=1536, kv_lora_rank=512, qk_rope_head_dim=64, num_heads=96, qk_head_dim=192, v_head_dim=128,
                                 fused_qkv_a_proj=Lin("qkv_a", 2112, i8(2112, HID, full)), q_b_proj=Lin("q_b", 18432, i8(18432, 1536)),
                                 g_proj=Lin("g_proj", 12288), o_proj=Lin("o_proj", HID), q_a_layernorm=norm(1536), kv_a_layernorm=norm(512),
                                 indexer=ix, mla_attn=mla)


# ---- 2. the weights
w = layer(full=True)
uk0, uv0 = w.mla_attn.W_UK_T.clone(), w.mla_attn.W_UV.clone()
check("vLLM's W_UK and W_UV do not lie as the kernels read them", not C._laid(w.mla_attn), str(w.mla_attn.W_UK_T.stride()))
C.lay(w.mla_attn)
uk, uv = w.mla_attn.W_UK_T, w.mla_attn.W_UV
check("lay(): the same values, [head][output][512]", torch.equal(uk, uk0) and torch.equal(uv, uv0) and C._laid(w.mla_attn)
      and uk.stride() == (256 * 512, 512, 1) and uv.stride() == (256 * 512, 1, 512)
      and uv.data_ptr() == uk.data_ptr() + 2 * 128 * 512, f"{uk.stride()} {uv.stride()}")
at = uk.data_ptr()
C.lay(w.mla_attn)
check("lay() again: nothing moves", w.mla_attn.W_UK_T.data_ptr() == at)
a = w.fused_qkv_a_proj._k31_i8[0]
codes, scales = w8i.unpack(a.q, a.N, a.K, 4).clone(), a.s.clone()
wkv = w.indexer.wkv_index.weight
m = C.qkvk(a, wkv)
mc = w8i.unpack(m.q, m.N, m.K, 4)
q2, s2, _ = w8i.quantize(torch.cat([wkv.float(), torch.zeros(32, HID)]))
check("qkvk(): qkv_a's rows, the index key projection's 160 in int8, 32 of zeros",
      (m.N, m.K, m.spw) == (2304, HID, 4) and torch.equal(mc[:2112], codes) and torch.equal(m.s[:2112], scales)
      and torch.equal(mc[2112:], w8i.unpack(q2, 192, HID, 4)) and torch.equal(m.s[2112:], s2) and bool((mc[2272:] == 128).all()))
near = float(((mc[2112:2272].float() - 128) * m.s[2112:2272, None] - wkv.float()).norm() / wkv.float().norm())
check("  the 160 rows are wkv's within int8's steps", near < 0.02, f"relative {near:.4f}")
check("  qkv_a's own codes and scales are views of it, the same values", a.q.data_ptr() == m.q.data_ptr()
      and a.s.data_ptr() == m.s.data_ptr() and torch.equal(w8i.unpack(a.q, a.N, a.K, 4), codes) and torch.equal(a.s, scales))
check("  its scratch is its own size", m.y32.numel() == 8 * 2304 and m.ctr.numel() == 144 and m.rows == a.rows)

# ---- 3. why_not
check("the served layer is taken", C.why_not(layer()) is None, str(C.why_not(layer())))


def refused(what, change, word):
    v = layer()
    change(v)
    why = C.why_not(v)
    check(f"refused: {what}", why is not None and word in why, repr(why))


refused("MXFP4 index keys", lambda v: setattr(v.indexer, "use_fp4_cache", True), "fp8i4")
refused("another rank of q_a", lambda v: setattr(v, "q_lora_rank", 1024), "shapes")
refused("qkv_a not in int8", lambda v: v.fused_qkv_a_proj.__dict__.pop("_k31_i8"), "qkv_a")
refused("q_b not in int8", lambda v: v.q_b_proj.__dict__.pop("_k31_i8"), "q_b")
refused("no int8 copy of wq", lambda v: v.indexer.wq_index.__dict__.pop("_k31_wq8"), "wq")
refused("wkv quantized", lambda v: setattr(v.indexer.wkv_index, "weight", torch.zeros((160, HID), dtype=torch.float8_e4m3fn)), "wkv")
refused("a key cache in BF16", lambda v: setattr(v.mla_attn, "kv_cache", torch.zeros((1, 100, 576), dtype=torch.uint8)), "MLA cache")
refused("W_UK in FP32", lambda v: setattr(v.mla_attn, "W_UK_T", torch.zeros(96, 128, 512)), "W_UK")
refused("two norm epsilons", lambda v: setattr(v.q_a_layernorm, "variance_epsilon", 1e-6), "norms")
refused("a BF16 index key norm", lambda v: setattr(v.indexer, "k_index_norm", norm(128)), "index key norm")
refused("another scale of the index weights", lambda v: setattr(v.indexer, "index_softmax_scale", 1.0), "scale")

# ---- 4. plan
check("the shapes of 4 conversations with 4 drafts, of 8 with 7, without drafts",
      C.shapes_for(4, 4) == [(5, 5), (10, 5), (15, 5), (20, 5)] and C.shapes_for(8, 7) == [(8, 8), (16, 8)]
      and C.shapes_for(2, 0) == [(1, 1), (2, 1)], str((C.shapes_for(4, 4), C.shapes_for(8, 7))))


class Fused:
    """vLLM's FusedIndexer as the chain uses it."""
    made = []

    def __init__(self, ix, shapes, dev, rows, hold=(), page=0):
        self.args, self.ctas = (tuple(shapes), rows, tuple(sorted(hold)), page), 152
        self.out, self.valid = torch.zeros((rows, 2048), dtype=torch.int32), torch.zeros(rows, dtype=torch.int32)
        self.kernels = {}
        Fused.made.append(self)

    def compile(self, rows, q):
        return rows, q, self.ctas

    def run(self, q8, hw, dm, table, block_rows, rows, q):
        self.last = q8, hw, dm, table, block_rows, rows, q
        assert (rows, q) in self.kernels
        log.append((CUR[-1].name, "scores and top-k"))
        return self.out[:rows], self.valid[:rows]


up = types.SimpleNamespace(FusedIndexer=Fused, supports=lambda ix, r, q: None)
name = "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.indexer"
sys.modules[name], dsa_pkg.indexer = up, up
C._host = lambda: types.SimpleNamespace(to_cute=lambda t, *a: t)
values = []


def value(c, latent, g):
    values.append((latent, g))
    log.append((CUR[-1].name, "W_UV and the gate"))
    return torch.empty((latent.shape[0], 12288), dtype=bf16)


C.value = value
qkvk0, seen = C.qkvk, []


def qkvk(a_, wkv_):
    """qkvk's stand-in: rows without a kernel."""
    class M:
        K = HID

        def __call__(self, x):
            log.append((CUR[-1].name, "qkv_a"))
            y = torch.empty((x.shape[0], 2304), dtype=bf16)
            seen.append(y)
            return y
    return M()


C.qkvk = qkvk
lines = []
ws = [layer(i) for i in range(3)]
refuse = layer(9)
refuse.indexer.use_fp4_cache = True
n = C.prepare(ws + [refuse], 4, 4, lines.append)
check("prepare(): a chain for each layer that can have one, a line for the others", n == 3 and all(hasattr(v, "_k31_chain") for v in ws)
      and not hasattr(refuse, "_k31_chain") and any("not built for layers.9.attn (MXFP4" in x for x in lines)
      and any("3 DSA layers, steps of 5, 10, 15, 20 rows (5 a conversation), the attention on 56 and the scorer on 56" in x for x in lines), str(lines))
f = ws[0]._k31_chain.f
check("  the scorer on 56 processors, its top-k in rows of the MLA cache's pages", f.args == ((), 20, ((5, 5), (10, 5), (15, 5), (20, 5)), PAGE)
      and f.kernels == {(r, 5): (r, 5, 56) for r in (5, 10, 15, 20)}, str(f.args))
warmed = [k for _, k, *_ in log]
check("  every kernel launched once for each shape before any capture", all(warmed.count(k) == 4 for k in ("scores and top-k", "attention",
      "W_UV and the gate", "qkv_a")) and warmed.count("query") == warmed.count("index") == 1 + 2 + 2 + 3, str({k: warmed.count(k) for k in set(warmed)}))
check("  on rows without a cache slot", len(L.slots) == 2 * (5 + 10 + 15 + 20) and set(L.slots) == {-1}
      and int(ws[0].mla_attn.kv_cache.max()) == 0)

T4 = {t: (torch.arange(t, dtype=torch.int64) + 7, torch.arange(t, dtype=torch.int64) + 90) for t in (1, 5, 10, 15, 20, 25)}


def call(v, T, decodes, **ch):
    """(forward context, indexer metadata, MLA slots) of a uniform decode step."""
    dm = types.SimpleNamespace(seq_lens=torch.zeros((T, 1), dtype=torch.int32), block_table=torch.zeros((T, 4), dtype=torch.int32),
                               decode_is_uniform=ch.get("uniform", True))
    im = types.SimpleNamespace(num_prefills=ch.get("prefills", 0), num_decodes=decodes, num_decode_tokens=ch.get("tokens", T), decode=dm,
                               slot_mapping=T4[T][1])
    mm = types.SimpleNamespace(num_decode_tokens=T, num_actual_tokens=T, num_prefills=0, block_size=ch.get("page", PAGE), shardq=None,
                               block_table=torch.zeros((decodes, 4), dtype=torch.int32))
    return types.SimpleNamespace(attn_metadata={v.mla_attn.layer_name: mm}), im, T4[T][0]


v = ws[1]
ok = {T: C.plan(v, *call(v, T, T // 5), T) for T in (5, 10, 15, 20)}
check("plan(): steps of 1 to 4 conversations", all(g is not None and g[0] is v._k31_chain and g[3] == 5 for g in ok.values()))
for what, T, n_, ch in (("a step with a prompt in it", 5, 1, dict(prefills=1)), ("a step of one row", 1, 1, {}),
                        ("5 rows of 5 conversations", 5, 5, {}), ("25 rows", 25, 5, {}), ("conversations of unequal rows", 10, 2, dict(uniform=False)),
                        ("a padded count", 10, 2, dict(tokens=9)), ("another page size", 5, 1, dict(page=64))):
    check(f"plan(): not for {what}", C.plan(v, *call(v, T, n_, **ch), T) is None)
had, v.mla_attn.kv_cache = v.mla_attn.kv_cache, v.mla_attn.kv_cache.clone()
check("plan(): not on another KV cache than the chain was built for", C.plan(v, *call(v, 5, 1), 5) is None)
v.mla_attn.kv_cache = had

# ---- 5. run

F._breakable = lambda: False
FP8T = torch.float8_e4m3fn
for T in (5, 20):
    log.clear(), L.calls.clear(), Impl.sms.clear(), seen.clear(), values.clear()
    x = torch.empty((T, HID), dtype=bf16)
    fc, im, slots = call(v, T, T // 5)
    y = C.forward(v, x, (fc, im, slots))
    n8 = (T + 7) // 8
    want = [("main", "qkv_a"), ("index", "behind", "main")] + [("index", "index")] * n8 + [("index", "scores and top-k")] + \
           [("main", "query")] * n8 + [("gate", "behind", "main"), ("gate", "g_proj"), ("main", "waits", "index: scores and top-k"),
                                       ("main", "attention"), ("main", "waits", "gate: g_proj"), ("main", "W_UV and the gate"), ("main", "o_proj")]
    check(f"run(), {T} rows: qkv_a, the index branch beside the query, g_proj behind the query, the joins, o_proj",
          log == want and tuple(y.shape) == (T, HID), "" if log == want else str(log))
    check(f"  FlashInfer told of {'56' if T <= 6 else '152'} processors", Impl.sms == [56 if T <= 6 else 152] and fd.get_device_sm_count(0) == 152,
          str(Impl.sms))
    c, p, qb, uk = v._k31_chain, seen[0].data_ptr(), v.q_b_proj._k31_i8[0], v.mla_attn.W_UK_T
    qs, xs = [a for k, a in L.calls if k == "query"], [a for k, a in L.calls if k == "index"]
    query, kv, rows, valid, lay_, bs, dec = Impl.args
    good = query.dtype == FP8T and tuple(query.shape) == (T, 128, 576) and rows.data_ptr() == c.f.out.data_ptr() and bs == PAGE and dec
    for j, a in enumerate(qs):
        good &= (a.w, a.scale, a.p, a.ld, a.T) == (qb.q.data_ptr(), qb.s.data_ptr(), p + 2 * 8 * j * 2304, 2304, min(8, T - 8 * j))
        good &= (a.query, a.kv, a.slots) == (query.data_ptr() + 8 * j * 128 * 576, v.mla_attn.kv_cache.data_ptr(), slots.data_ptr() + 64 * j)
        good &= (a.uk, a.uk_head, a.kv_block, a.q_heads, a.page, a.h0, a.nh) == (uk.data_ptr(), 256 * 512, PAGE * 576, 128, PAGE, 0, 96)
    check(f"  the query kernel's arguments, {len(qs)} launch(es)", good and sum(a.T for a in qs) == T)
    q8, hw = c.f.last[:2]
    good = c.f.last[2] is im.decode and c.f.last[3] is fc.attn_metadata[v.mla_attn.layer_name].block_table and c.f.last[4:] == (PAGE, T, 5)
    for j, a in enumerate(xs):
        good &= (a.w, a.p, a.wkv, a.ld, a.kld) == (v.indexer.wq_index._k31_wq8.q.data_ptr(), p + 2 * 8 * j * 2304,
                                                   p + 2 * (8 * j * 2304 + 2112), 2304, 2304)
        good &= (a.q_out, a.w_out, a.slots) == (q8.data_ptr() + 8 * j * 4096, hw.data_ptr() + 8 * j * 64, im.slot_mapping.data_ptr() + 64 * j)
        good &= (a.cache, a.cache_page, a.T) == (v.indexer.k_cache.kv_cache.data_ptr(), 64 * 132, min(8, T - 8 * j))
    check("  the index kernel's arguments, and the scorer's", good and len(xs) == n8)
# g_proj in FP8 (fp6.py's fp8c): its input is quantized beside qkv_a, its GEMM starts where g_proj does

fp8_utils.per_token_group_quant_fp8 = lambda x_, g_, **k: (log.append((CUR[-1].name, "g_proj's input in FP8")), (x_, x_[:, :2]))[1]
setattr(torch.ops._C, "cutlass_scaled_mm", lambda g_, xq, wq_, sx, sw_, b: log.append((CUR[-1].name, "g_proj's GEMM")))
v.g_proj._k31_c8 = (torch.empty((12288, HID)), torch.empty((96, 2)), 12288)
log.clear()
C.forward(v, torch.empty((5, HID), dtype=bf16), call(v, 5, 1))
order = [k for _, k, *_ in log if k not in ("behind", "waits")]
check("g_proj as the profiles have it (FP8): quantized beside qkv_a, its GEMM behind the query", order[:2] == ["g_proj's input in FP8", "qkv_a"]
      and order.index("g_proj's GEMM") == order.index("query") + 1 and ("gate", "g_proj's GEMM") in log, str(order))
F._breakable = lambda: True
check("a breakable graph's capture: dsa_fused's path", C.forward(v, torch.empty((5, HID), dtype=bf16), call(v, 5, 1)) is None)
F._breakable = lambda: False
check("a step that is not taken: None", C.forward(v, torch.empty((25, HID), dtype=bf16), call(v, 25, 5)) is None)
check("a layer without a chain: None", C.forward(refuse, torch.empty((5, HID), dtype=bf16), call(refuse, 5, 1)) is None)

# ---- 6. prepare()'s failures
lines.clear()
ws2 = [layer(20), layer(21)]
Fused.compile = lambda self, rows, q: 1 / 0
n = C.prepare(ws2, 4, 4, lines.append)
check("a kernel that does not compile: every layer keeps dsa_fused's path, with a line", n == 0 and not any(hasattr(k, "_k31_chain") for k in ws2)
      and "not built for every layer (ZeroDivisionError" in lines[0], str(lines))
lines.clear()
check("no DSA layer on dsa_fused's path: a line", C.prepare([], 4, 4, lines.append) == 0 and "off: no DSA layer" in lines[0])
lines.clear()
many = [layer(30 + i) for i in range(6)]
for k in many:
    k.indexer.use_fp4_cache = True
check("six layers refused: three lines, the last with the count", C.prepare(many, 4, 4, lines.append) == 0 and len(lines) == 3
      and "3 more layers alike" in lines[2], str(lines))

# ---- 7. dsa_fused and the hook
took = []
C.forward = lambda w_, x_, ready: took.append(x_) or "the chain's"
check("dsa_fused asks the chain first", F._fused_forward(v, None, "x", "ready") == "the chain's" and took == ["x"])
F.CHECK = 1
try:
    F._fused_forward(types.SimpleNamespace(), None, "x", ("fc", "im", "ms"))
except AttributeError:
    pass
check("... not under K31_DSA_FUSED_CHECK (it compares with vLLM's path)", took == ["x"])
F.CHECK = 0

told, asked = [], []
H._LOG = told.append
C.prepare = lambda *a: asked.append(a)
runner = types.SimpleNamespace(scheduler_config=types.SimpleNamespace(max_num_seqs=4), speculative_config=types.SimpleNamespace(num_speculative_tokens=4))
H.DSA_FUSED, H.WINDOW = True, False
H._dsa_chain(runner)
runner.speculative_config = None
H._dsa_chain(runner)
check("the hook builds it for the server's conversations and drafts", [a[:3] for a in asked] == [(F.LAYERS, 4, 4), (F.LAYERS, 4, 0)], str(asked))
asked.clear()
H.WINDOW = True
H._dsa_chain(runner)
H.WINDOW, H.DSA_FUSED = False, False
H._dsa_chain(runner)
check("... and says why it does not", not asked and "off with K31_DEFER" in told[0] and "off with K31_DSA_FUSED=0" in told[1], str(told))
src = inspect.getsource(H._patch_runner)
check("... before graph capture", src.index("_dsa_chain(self)") < src.index("return orig_capture(self, *a, **kw)"))

# ---- 8. the loader (fp6.py): wq's int8 copy beside vLLM's FP8 weight, for the indexers alone
from vllm.model_executor.layers.quantization.online import fp8 as of  # noqa: E402

from k31_engine import fp6  # noqa: E402

cls, kept = of.Fp8PerBlockOnlineLinearMethod, []
cls.process_weights_after_loading = lambda self, lay_: kept.append(lay_.prefix)     # (vLLM's own needs a GPU)
fp6.install(log.append)
weights = (torch.randn(4096, 1536) * 1536 ** -0.5).to(bf16)
method = types.SimpleNamespace(get_weight_for_quantization=lambda lay_: weights)
got = []
for on_, pre in ((True, "model.layers.3.self_attn.dsa_indexer.wq_index"), (True, "model.layers.3.self_attn.other"),
                 (False, "model.layers.3.self_attn.dsa_indexer.wq_index")):
    lay_ = types.SimpleNamespace(prefix=pre)
    fp6.DSA_CHAIN = on_
    cls.process_weights_after_loading(method, lay_)
    got.append(getattr(lay_, "_k31_wq8", None))
fp6.DSA_CHAIN = True
near = 1.0
if got[0] is not None:
    near = float(((w8i.unpack(got[0].q, 4096, 1536, 4).float() - 128) * got[0].s[:, None] - weights.float()).norm() / weights.float().norm())
check("fp6.py: an int8 copy of the index query's weights with the chain on, vLLM's own FP8 weight as before", got[0] is not None
      and (got[0].N, got[0].K, got[0].spw) == (4096, 1536, 4) and near < 0.02 and got[1:] == [None, None] and len(kept) == 3,
      f"relative {near:.4f}")

# ---- 9. vLLM's own classes
sys.modules[name], dsa_pkg.indexer = real_up, real_up
sig = list(inspect.signature(real_up.FusedIndexer.__init__).parameters)
run = list(inspect.signature(real_up.FusedIndexer.run).parameters)
text = inspect.getsource(real_up.FusedIndexer)
check("vLLM: FusedIndexer(indexer, shapes, device, max_rows, hold, page), compile(rows, q), run(...), supports(indexer, rows, q)",
          sig[1:5] == ["indexer", "shapes", "device", "max_rows"] and {"hold", "page"} <= set(sig)
          and run[1:] == ["q_fp8", "head_w", "index_decode", "block_table", "block_rows", "rows", "q"]
          and list(inspect.signature(real_up.FusedIndexer.compile).parameters) == ["self", "rows", "q"]
          and list(inspect.signature(real_up.supports).parameters) == ["indexer", "rows", "q"]
          and "self.ctas = " in text and "self.kernels = {shape: self.compile(*shape) for shape in shapes}" in text, f"{sig} {run}")

check("vLLM: MlaValue(heads, batch, q), its arguments (latent, w_uv, gate, lengths, output)",
      list(inspect.signature(mv.MlaValue.__init__).parameters) == ["self", "heads", "batch", "q"]
      and "latent, w_uv, gate, lengths, output = args" in inspect.getsource(mv.MlaValue))

mqa = list(inspect.signature(fis.FlashInferMLASparseImpl._forward_mqa_kernel).parameters)
check("vLLM: FlashInferMLASparseImpl._forward_mqa_kernel(q, kv_cache, rows, valid, layer=, block_size=, is_decode=)",
      {"layer", "block_size", "is_decode"} <= set(mqa) and len(mqa) >= 8, str(mqa))
check("FlashInfer: its splits follow get_device_sm_count, looked up in flashinfer.mla._core at every call",
      "get_device_sm_count(" in inspect.getsource(fd))
print("DSA CHAIN CPU: " + ("ALL PASS" if not fails else "FAILED: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
