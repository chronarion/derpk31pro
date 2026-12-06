"""Where MegaMoE's fixed cost goes at decode sizes: the overlay's kernel with timestamps inside (VARIANT=stamps in
k31_fork_common: %globaltimer + %clock64 written by thread 0 of each warp role at fixed points into a buffer of its
own; never deployed). The kernel's own work is unchanged; the stamps are extra stores.

Per call: [an L2 flush] -> vLLM's prep -> a one-thread kernel that stamps the time (the predecessor's end) -> MegaMoE,
eagerly and as a CUDA graph replay (the engine's form), with PDL as vLLM serves it (PDL=1). Routings of T rows over nd
distinct experts, R of them from disjoint pools (as tests/fork/mm_l2_test.py). For each (T, nd, form), the median over
R calls of each stamp's min / median / max over CTAs, in us from the first CTA's entry, and these intervals:
  launch    predecessor stamp -> first CTA entry (launch latency left after PDL)
  setup     entry -> dependency wait done (warp 0: barrier init, TMEM alloc, cluster syncs, the wait itself)
  to MMA    entry -> the first MMA task (leader CTAs, median): scheduler start-up and the first task's claim
  L1->L2    first MMA task -> first L2 (down) task (MMA warp, median over CTAs that ran one)
  tail      the last epilogue task's start (max over CTAs) -> epilogue grid sync done (max)
  combine   epilogue grid sync done (max) -> combine done (max)
  total     entry -> combine done (max)
The fixed part is what does not grow with nd: compare nd = 1, 2 with 16, 24 (the line 'fit' gives intercept and
slope per expert of every interval over the nd sweep).
env: E (256), TS (5,10), NDS (1,2,4,8,16,24), R (8), FLUSH (1: 256 MB written before every call), PDL (1).
Run: tests/fork/run_mm_stamps.sh (copies the overlay's include tree with the variant applied; fresh JIT cache).
"""
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k31_fork_common as c  # noqa: E402

E = int(os.environ.get("E", "256"))
TS = [int(v) for v in os.environ.get("TS", "5,10").split(",")]
NDS = [int(v) for v in os.environ.get("NDS", "1,2,4,8,16,24").split(",")]
R = int(os.environ.get("R", "8"))
FLUSH = os.environ.get("FLUSH", "1") == "1"
os.environ.setdefault("PDL", "1")
TMAX = 64
NS = 2 * c.STAMP_SLOTS
dev = c.dev
STAMPS = torch.zeros(160 * NS, dtype=torch.int64, device=dev)       # (160 = derpseek's kMaxSMs; the GB300 has 152)
PRE = torch.zeros(4, dtype=torch.int64, device=dev)
os.environ["DEFINES"] = ",".join(d for d in (os.environ.get("DEFINES", ""), f"K31_STAMP_PTR={hex(STAMPS.data_ptr())}ULL") if d)
os.environ["VARIANT"] = "stamps"
os.environ["FORK_VIA"] = "copy"
os.environ.setdefault("MODE", "fork")
g = torch.Generator(device=dev).manual_seed(0)
dg, desc = c.import_dg()
NSM = torch.cuda.get_device_properties(0).multi_processor_count
print(f"device {torch.cuda.get_device_name(0)}, {NSM} SMs; headers: {desc}", flush=True)

try:                                         # the predecessor's stamp: one program, %globaltimer
    import triton
    import triton.language as tl

    @triton.jit
    def _pre(p):
        x = tl.load(p + 1)
        t = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,l", [x], dtype=tl.int64, is_pure=False, pack=1)
        tl.store(p, t)

    def pre():
        _pre[(1,)](PRE)
    pre()
    torch.cuda.synchronize()
    assert int(PRE[0]) > 0, "no timestamp"
except Exception as e:  # noqa: BLE001
    print(f"(no predecessor stamp: {type(e).__name__}: {e})", flush=True)
    pre = None

group = c.init_group(29598)
from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs  # noqa: E402

exp = c.make_experts(E, g, TMAX, "mms.experts")
kw = dict(exp._kernel_kwargs)
b4 = c.bank(exp)
symm = dg.get_symm_buffer_for_mega_moe(group, E, TMAX, c.K, c.H, c.I, activation="situ", mma_type="fp8xfp4")
Y = torch.empty(TMAX, c.H, dtype=torch.bfloat16, device=dev)
FL = torch.empty(256 << 20, dtype=torch.uint8, device=dev) if FLUSH else None


def cycles_per_us():
    torch.cuda._sleep(1000)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    torch.cuda._sleep(2_000_000)
    e1.record()
    torch.cuda.synchronize()
    return 2_000_000 / (e0.elapsed_time(e1) * 1e3)


def call(x, ids, w, T):
    if FL is not None:
        FL.fill_(1)
    prepare_megamoe_inputs(x, w, ids, symm.x[:T], symm.x_sf[:T], symm.topk_idx[:T], symm.topk_weights[:T])
    if pre is not None:
        pre()
    dg.fp8_fp4_mega_moe(Y[:T], (b4[0], b4[1]), (b4[2], b4[3]), symm, fast_math=True, **kw)


def routings(T, nd):
    out = []
    perm = torch.randperm(E, device=dev, generator=g)
    for r in range(R):
        pool = perm[(r * nd) % E:(r * nd) % E + nd]
        if pool.numel() < nd:
            pool = perm[:nd]
        valid = min(c.K, nd)
        ids = torch.full((T, c.K), -1, dtype=torch.int64, device=dev)
        ids[:, :valid] = pool[(torch.arange(T, device=dev)[:, None] * valid + torch.arange(valid, device=dev)[None, :]) % nd]
        x, w = c.make_inputs(T, ids, g)
        out.append((x, ids, w))
    return out


def read():
    """one call's stamps -> {slot: [us from the first entry, per CTA that wrote it]}, the predecessor's offset, and
    per-CTA cycle stamps"""
    s = STAMPS.view(160, NS)[:NSM].cpu()
    p = int(PRE[0])
    t0 = int(s[:, 0][s[:, 0] > 0].min())
    out = {}
    for slot in c.STAMP_NAMES:
        v = s[:, slot]
        out[slot] = [(int(t) - t0) / 1e3 for t in v[v > 0]]
    cyc = {slot: s[:, c.STAMP_SLOTS + slot] for slot in c.STAMP_NAMES}
    return out, ((t0 - p) / 1e3 if p else None), cyc, s


def stats(v):
    return (min(v), statistics.median(v), max(v)) if v else None


def summarize(calls):
    """median over calls of per-call min / median / max per slot, and of the intervals"""
    per_slot = {}
    for slot in c.STAMP_NAMES:
        st = [stats(o[slot]) for o, _p, _c, _s in calls if o[slot]]
        if st:
            per_slot[slot] = tuple(statistics.median(x[i] for x in st) for i in range(3))
    iv = {}

    def med(f):
        v = [f(o, p) for o, p, _c, _s in calls]
        v = [x for x in v if x is not None]
        return statistics.median(v) if v else None
    iv["launch"] = med(lambda o, p: p)
    iv["setup"] = med(lambda o, p: statistics.median(o[1]) if o[1] else None)
    iv["to MMA"] = med(lambda o, p: statistics.median(o[8]) if o[8] else None)
    iv["L1->L2"] = med(lambda o, p: (statistics.median(o[20]) - statistics.median(o[8])) if o[20] and o[8] else None)
    iv["tail"] = med(lambda o, p: (max(o[13]) - max(o[11])) if o[13] and o[11] else None)
    iv["combine"] = med(lambda o, p: (max(o[14]) - max(o[13])) if o[14] and o[13] else None)
    iv["total"] = med(lambda o, p: max(o[14]) if o[14] else None)
    return per_slot, iv


CPU = cycles_per_us()
gran = []
results = {}
for T in TS:
    for nd in NDS:
        rt = routings(T, nd)
        for form in ("eager", "graph"):
            calls = []
            if form == "eager":
                for _ in range(2):
                    call(*rt[0], T)                  # JIT + warm-up
                torch.cuda.synchronize()
                for i in range(R):
                    STAMPS.zero_()
                    PRE.zero_()
                    torch.cuda.synchronize()
                    call(*rt[i % len(rt)], T)
                    torch.cuda.synchronize()
                    calls.append(read())
            else:
                graphs = []
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for item in rt:
                        call(*item, T)
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
                for item in rt:
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr):
                        call(*item, T)
                    graphs.append(gr)
                for gr in graphs:
                    gr.replay()
                torch.cuda.synchronize()
                for i in range(R):
                    STAMPS.zero_()
                    PRE.zero_()
                    torch.cuda.synchronize()
                    graphs[i % len(graphs)].replay()
                    torch.cuda.synchronize()
                    calls.append(read())
                del graphs
            for o, _p, _c, s in calls:               # the timer's step: the smallest nonzero gap between stamps
                v = sorted(set(int(t) for t in s[:, :c.STAMP_SLOTS].flatten().tolist() if t > 0))
                d = [b - a for a, b in zip(v, v[1:]) if b > a]
                if d:
                    gran.append(min(d))
            per_slot, iv = summarize(calls)
            results[(T, nd, form)] = (per_slot, iv)
            f = lambda x: "  n/a" if x is None else f"{x:5.1f}"     # noqa: E731
            print(f"T={T:2d} nd={nd:2d} {form:5s}: " + " | ".join(f"{k} {f(v)}" for k, v in iv.items()), flush=True)
        if nd in (1, NDS[len(NDS) // 2], NDS[-1]):
            per_slot = results[(T, nd, "graph")][0]
            print(f"  stamps T={T} nd={nd} graph (us from the first entry: min / median / max over CTAs):")
            for slot in sorted(per_slot, key=lambda k: per_slot[k][1]):
                a, m, b = per_slot[slot]
                print(f"    {c.STAMP_NAMES[slot]:20s} {a:7.2f} {m:7.2f} {b:7.2f}")
print(f"globaltimer step: {min(gran) if gran else 'n/a'} ns (smallest gap seen); SM clock {CPU:.0f} cycles/us", flush=True)
for T in TS:                                          # intercept and slope per expert of every interval, graph form
    for k in ("launch", "setup", "to MMA", "L1->L2", "tail", "combine", "total"):
        pts = [(nd, results[(T, nd, "graph")][1][k]) for nd in NDS if results[(T, nd, "graph")][1][k] is not None]
        if len(pts) >= 2:
            n = len(pts)
            mx, my = sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n
            sxx = sum((p[0] - mx) ** 2 for p in pts)
            b = sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx if sxx else 0.0
            print(f"fit T={T:2d} {k:8s}: {my - b * mx:6.2f} us + {b:5.2f} us per expert ({n} points)", flush=True)
print("done", flush=True)
