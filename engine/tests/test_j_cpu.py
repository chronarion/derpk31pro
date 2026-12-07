"""CPU check of K31_BAND_J (1.6, Fable round 16's J), no GPU:
  1. band._Joint is rtxband_fused.cu's JointArgs: 720 bytes, the same field offsets.
  2. band.Fused.qsend_joint / finish_joint with the joint build's library (loaded on the CPU; its launch functions
     replaced by catchers): every block's call block as Fused.qsend / finish would pack it for that block alone (ids,
     weights, rows, served flags at the block's rows, T, layer, flags with the cap, the prior), nb, the layer's words
     and the per-block allowance.
  3. hook._joint_moe with stand-ins for the CUDA streams / events and the kernels (per-block stand-ins whose result for
     a row depends on that row only, joint stand-ins that do each block's part): with K31_BAND_J the band stream
     carries one send launch, the fin stream one cut-mean launch and one finish launch, MegaMoE waits for the send's
     event, no tag copies; the outputs, the cut-mean sums and the RMSNorm statistics equal the per-block path's; 1, 2
     and 4 blocks (one of them without band picks), cut-mean on and off, one and two dense chunks.
  python3 tests/test_j_cpu.py   (in the image: torch on CPU; /engine on sys.path; K31_BAND_J_LIB = the joint build)
"""
import contextlib
import ctypes
import itertools
import os
import sys
import types

os.environ.pop("K31_BAND_J", None)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import band, hook, unitk  # noqa: E402
from k31_engine import defer as dm  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


# ---------------------------------------------------------------------------------------------------- 1. layout
off = {f: getattr(band._Joint, f).offset for f in ("blk", "nb", "pad0", "jtags", "jtpub", "jstatus", "jcount",
                                                     "jdone")}
check("_Joint = JointArgs: 720 bytes, blk 0, nb 672, jtags 680, jtpub 688, jstatus 696, jcount 704, jdone 712",
      ctypes.sizeof(band._Joint) == 720 and off == {"blk": 0, "nb": 672, "pad0": 676, "jtags": 680, "jtpub": 688,
                                                    "jstatus": 696, "jcount": 704, "jdone": 712}, f"({off})")

# ---------------------------------------------------------------------------------------------------- 2. packing
lib = os.environ.get("K31_BAND_J_LIB", "/engine/band/librtxband_fused_j.so")
gb = types.SimpleNamespace(seg=0x7000, st=torch.zeros(20, dtype=torch.int64), timeout_ns=60_000)
try:
    fz = band.Fused(lib, gb)
except OSError as e:
    fz = None
    check(f"the joint build loads ({lib})", False, f"({e})")
if fz is not None:
    check("the joint build has the joint kernels", fz.has_joint, lib)
    caught = {}

    def catch(name):
        def f(jp, stream, *rest):
            j = ctypes.cast(jp, ctypes.POINTER(band._Joint)).contents
            caught[name] = (bytes(ctypes.string_at(ctypes.addressof(j), ctypes.sizeof(j))), rest)
            return 0
        return f
    fz.lib = types.SimpleNamespace(rtxband_fused_qsend_joint=catch("send"), rtxband_fused_finish_joint=catch("finish"),
                                   rtxband_fused_qsend=None)
    torch.cuda.current_stream = lambda *a, **k: types.SimpleNamespace(cuda_stream=0)
    jbuf = {k: torch.zeros(4, dtype=torch.int64) for k in ("tags", "tpub", "status", "done")}
    jbuf["count"] = torch.zeros(4, dtype=torch.int32)
    g = torch.Generator().manual_seed(1)
    rm, bm, stats = torch.zeros(896, dtype=torch.int32), torch.zeros(896, dtype=torch.int32), torch.zeros(3, dtype=torch.int32)
    blocks, served_rows = [], torch.zeros(20, 16, dtype=torch.int32)
    for a, b in ((0, 5), (5, 10), (10, 15)):
        blocks.append((torch.randint(0, 896, (b - a, 16), generator=g, dtype=torch.int32), torch.rand(b - a, 16),
                       torch.randn(b - a, band.H).bfloat16(), served_rows[a:b]))
    fz.set_prior([1.0, 0.7, 0.4, 0.2, 0.1], graphs_only=False)
    fz.qsend_joint(blocks, rm, bm, stats, 37, jbuf, cap=8)
    j = band._Joint.from_buffer_copy(caught["send"][0])
    ok = j.nb == 3 and j.jtags == jbuf["tags"].data_ptr() and j.jcount == jbuf["count"].data_ptr() and \
        j.jdone == jbuf["done"].data_ptr() and caught["send"][1] == (fz.qsend_v,)
    for k, (ids, w, x, sv) in enumerate(blocks):
        f = j.blk[k]
        ok &= (f.ids, f.w, f.x, f.served, f.T, f.layer, f.stats, f.row_map, f.band_map) == \
            (ids.data_ptr(), w.data_ptr(), x.data_ptr(), sv.data_ptr(), 5, 37, stats.data_ptr(), rm.data_ptr(), bm.data_ptr())
        ok &= f.flags == band.FLAGS_MEGAMOE | (8 << 16) and f.prior_on == 1 and abs(f.prior[1] - 0.7) < 1e-6
        ok &= f.seg == gb.seg and f.st == gb.st.data_ptr()
    check("qsend_joint packs each block's call as qsend would (ids, weights, rows, served rows, T, layer, cap, prior)",
          bool(ok), f"(nb {j.nb})")
    out = torch.zeros(15, band.H).bfloat16()
    msum = torch.zeros(15, band.H)
    rstd = torch.zeros(16)
    fz.finish_joint([(out[a:b], msum[a:b], rstd[a:b]) for a, b in ((0, 5), (5, 10), (10, 15))], jbuf, eps=1e-6)
    j = band._Joint.from_buffer_copy(caught["finish"][0])
    ok = j.nb == 3 and j.jstatus == jbuf["status"].data_ptr()
    for k, (a, b) in enumerate(((0, 5), (5, 10), (10, 15))):
        f = j.blk[k]
        ok &= (f.out, f.msum, f.rstd, f.T, f.timeout_ns) == (out[a:b].data_ptr(), msum[a:b].data_ptr(),
                                                             rstd[a:b].data_ptr(), 5, 60_000)
        ok &= abs(f.eps - 1e-6) < 1e-9
    check("finish_joint packs each block's out / msum / rstd rows, T, the state's bound and eps", bool(ok))

# ---------------------------------------------------------------------------------------------------- 3. the hook
LOG = []
_ids = itertools.count(1)


class FakeStream:
    device = torch.device("cpu")

    def __init__(self, name=None):
        self.name = name or f"s{next(_ids)}"

    def wait_event(self, ev):
        LOG.append(("wait_event", self.name, ev.name))

    def wait_stream(self, other):
        LOG.append(("wait_stream", self.name, other.name))


class FakeEvent:
    def __init__(self, *a, **k):
        self.name = f"e{next(_ids)}"

    def record(self, stream=None):
        LOG.append(("record", (stream or CUR[-1]).name, self.name))


MAIN = FakeStream("main")
CUR = [MAIN]


@contextlib.contextmanager
def fake_stream_ctx(s):
    CUR.append(s)
    try:
        yield
    finally:
        CUR.pop()


torch.cuda.current_stream = lambda *a, **k: CUR[-1]
torch.cuda.Stream = lambda *a, **k: FakeStream()
torch.cuda.Event = FakeEvent
torch.cuda.stream = fake_stream_ctx


def launch(name):
    LOG.append(("launch", CUR[-1].name, name))


def row_send(ids, served):
    """one call's send stand-in: served flags (picks of even experts) and a tag (0 without such picks)"""
    if served is not None:
        served.reshape(-1)[:ids.numel()].copy_((ids % 2 == 0).int().reshape(-1))   # flat or row-shaped buffers
    return 0 if bool((ids % 2 != 0).all()) else 1000 + int(ids[0, 0])


STATE = {"tag": 0}


def fake_send(st, x, topk_ids, topk_weights, hinted=False, served=False):
    launch(f"send {x.shape[0]} rows")
    STATE["tag"] = row_send(topk_ids, served if served is not False else None)
    st._gb.st[1] = STATE["tag"]


def fake_qsend_joint(blocks, row_map, band_map, stats, layer, jbuf, cap=None):
    launch(f"joint send {len(blocks)} blocks")
    for j, (ids, w, x, served) in enumerate(blocks):
        jbuf["tags"][j] = row_send(ids, served)


def row_finish(out, msum, rstd, tag):
    v = out.float() + (0.0 if tag == 0 else 1.0 + (tag % 7)) + (msum if msum is not None else 0.0)
    out.copy_(v.to(torch.bfloat16))
    if rstd is not None:
        rstd[:out.shape[0]] = torch.rsqrt(out.float().pow(2).mean(-1) + 1e-6)


def fake_finish(st, out, msum=None, rstd=None, eps=0.0):
    launch(f"finish {out.shape[0]} rows")
    row_finish(out, msum, rstd, int(st._gb.st[1]))


def fake_finish_joint(parts, jbuf, eps=0.0, timeout_us=None):
    launch(f"joint finish {len(parts)} blocks")
    for j, (out, msum, rstd) in enumerate(parts):
        row_finish(out, msum, rstd, int(jbuf["tags"][j]))


def fake_plan(ids, w, row_map, bank_map, strong, S, **k):
    launch(f"plan {ids.shape[0]} rows")
    return (ids.int() % 7).int(), torch.full((16,), S, dtype=torch.int32)


def fake_cut_mean_pre(msum, rows, ids, w, mean, pids=None, band=None, served=None):
    launch(f"cut-mean {rows.shape[0]} rows")
    sv = served.reshape(-1)[:w.numel()].view_as(w).float() if served is not None else torch.zeros_like(w)
    v = (w * (1 - sv) * (rows.float() + 1)).sum(-1, keepdim=True)        # row by row
    msum.copy_(v.expand(-1, msum.shape[1]) * 0.01)


def fake_megamoe(self, x, w, rows, shared):
    launch(f"MegaMoE {x.shape[0]} rows")
    return (x[:, :band.H].float() * 0.5 + rows[:, :1].float()).to(torch.bfloat16).contiguous()


hook._band_send = fake_send
hook._band_finish = fake_finish
unitk.plan = fake_plan
dm.cut_mean_pre = fake_cut_mean_pre
dm.cut_mean = lambda out, rows, ids, w, mean, **k: (launch("cut-mean in place"), out.add_(0.25))
hook._orig["forward"] = fake_megamoe
hook.BAND_SERVED = True


def run(j_on: bool, sizes, nchunks: int, mean: bool, empty: int):
    LOG.clear()
    CUR[:] = [MAIN]
    hook.BAND_J = j_on
    hook.J0 = False
    hook._BSIDE["stream"] = None
    hook._FIN["stream"] = None
    T = sum(sizes)
    gbs = types.SimpleNamespace(st=torch.zeros(8, dtype=torch.int64))
    hook._BAND["gb"] = gbs
    hook._BAND["fused"] = types.SimpleNamespace(qsend_joint=fake_qsend_joint, finish_joint=fake_finish_joint,
                                                has_joint=True)
    hook._JT["msum"] = torch.zeros(T, band.H)
    st = types.SimpleNamespace(
        idx=5, row_map=torch.zeros(896, dtype=torch.int32), bank_map=torch.zeros(896, dtype=torch.int32),
        band_map=torch.zeros(896, dtype=torch.int32), band_ok=True, msum=torch.zeros(8, band.H),
        cut_mean=torch.zeros(4) if mean else None, jtags=torch.zeros(4, dtype=torch.int64),
        jserved=torch.zeros(4, 16 * 16, dtype=torch.int32), jserved_rows=torch.zeros(T, 16, dtype=torch.int32),
        jbuf={"tags": torch.zeros(4, dtype=torch.int64), "tpub": torch.zeros(4, dtype=torch.int64),
              "status": torch.zeros(4, dtype=torch.int64), "count": torch.zeros(4, dtype=torch.int32),
              "done": torch.zeros(4, dtype=torch.int64)},
        jrstd=torch.zeros(T), up_eps=1e-6, band_stats=None, band_cap=None,
        jstagers=[(lambda gr: (lambda ptr, stage: launch(f"stage {gr}")))(gr) for gr in range(hook.GROUPS)],
        bank_ptr=0, strong=3, score=None, stats=None, resmax=16, stage_cap=None, _gb=gbs)
    g = torch.Generator().manual_seed(len(sizes) * 10 + nchunks)
    x = torch.randn(T, band.H, generator=g).to(torch.bfloat16)
    w = torch.rand(T, 16, generator=g)
    ids = torch.randint(0, 896, (T, 16), generator=g)
    bnds, a = [], 0
    for n in sizes:
        bnds.append((a, a + n))
        a += n
    if empty is not None:                                # a block without band picks: all its experts odd
        a, b = bnds[empty]
        ids[a:b] = ids[a:b] | 1
    if nchunks == 1:
        chunks, fronts = [(0, T, bnds)], [(x, w, ids)]
    else:
        k = len(bnds) // 2
        m = bnds[k][0]
        chunks = [(0, m, bnds[:k]), (m, T, bnds[k:])]
        fronts = [(x[:m], w[:m], ids[:m]), (x[m:], w[m:], ids[m:])]
    lds = [FakeEvent() for _ in fronts]
    out = hook._joint_moe(None, st, chunks, fronts, lds)
    return list(LOG), out.clone(), hook._JT["msum"][:T].clone(), st.jrstd.clone()


for sizes, nch, mean, empty in (([5], 1, True, None), ([5, 5], 1, True, 1), ([5, 5, 5, 5], 1, True, 2),
                                ([5, 5, 5, 5], 2, False, 0), ([5, 6], 2, True, None)):
    l0, o0, m0, r0 = run(False, sizes, nch, mean, empty)
    l1, o1, m1, r1 = run(True, sizes, nch, mean, empty)
    nb = len(sizes)
    what = f"{nb} blocks {sizes}, {nch} chunk(s), cut-mean {'on' if mean else 'off'}, empty block {empty}"
    sends = [e for e in l1 if e[0] == "launch" and "send" in e[2]]
    cuts = [e for e in l1 if e[0] == "launch" and e[2].startswith("cut-mean")]
    fins = [e for e in l1 if e[0] == "launch" and "finish" in e[2]]
    mm = [i for i, e in enumerate(l1) if e[0] == "launch" and e[2].startswith("MegaMoE")]
    send_i = [i for i, e in enumerate(l1) if e[0] == "launch" and "send" in e[2]]
    rec = [e for e in l1[send_i[0] + 1:] if e[0] == "record"] if send_i else []
    waits_mm = mm and l1[mm[0] - 1][0] == "wait_event" and l1[mm[0] - 1][1] == "main" and rec and \
        l1[mm[0] - 1][2] == rec[0][2]
    ok_struct = len(sends) == 1 and sends[0][2] == f"joint send {nb} blocks" and len(fins) == 1 and \
        fins[0][2] == f"joint finish {nb} blocks" and (len(cuts) == (1 if mean else 0)) and bool(waits_mm)
    ok_bits = torch.equal(o0.view(torch.int16), o1.view(torch.int16)) and torch.equal(m0, m1) and torch.equal(r0, r1)
    old_sends = len([e for e in l0 if e[0] == "launch" and e[2].startswith("send")])
    check(f"J {what}: one send, {'one cut-mean, ' if mean else ''}one finish launch, MegaMoE after the send's event; "
          f"outputs, cut-mean sums and statistics equal the per-block path's ({old_sends} sends there)",
          ok_struct and ok_bits, f"(sends {len(sends)}, cut-means {len(cuts)}, finishes {len(fins)}, "
          f"MegaMoE waits {bool(waits_mm)}, bits {ok_bits})")
print(f"J CPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
