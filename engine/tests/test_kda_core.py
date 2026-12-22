"""K31_KDA_CORE's kernel (csrc/kdacore.cu, docs/decode-kernels.md) on the GB300, at Kimi K3.1's shapes (96 heads x 128 x 128
FP32 states, BF16 activations, 4 drafts), against the four kernels it replaces as the engine runs them (w8a16's
f_b_proj, vLLM's causal_conv1d_update, kda_recoverssm_verify and gated norm). No model, no server.
   engine/tests/run_unit.sh kdacore test_kda_core.py [SECTIONS="same many chain graph speed"]     (about 3 minutes; ~4 GB of
       HBM; engine/band/libkdacore.so and k31i8.so built). KDA_Q=8 SECTIONS="same chain graph bound": the 8-row blocks
Sections:
  same   one step on the same inputs: 5 rows; 3 of 5; 1; two requests (5 and 2 rows); a null request; heads 48-95 alone:
         outputs, the rolled convolution state, the verify records
  many   2, 3 and 4 conversations of 5 rows in one call: bit for bit a call for each
  chain  CHAIN_STEPS closed-loop steps (64), each core on its own states, vLLM's commit after each with accepted counts
         at the measured rates: how far apart the states and outputs get
  graph  captured in a CUDA graph and replayed with new inputs in the same buffers: bit for bit the eager run's
  speed  graphs of 24 calls of in_proj -> core -> o_proj over 6 layers' own weights: us per call without any core, with
         the four kernels, with this kernel, with and without programmatic launch
  bound  (KDA_Q above 5; K31_KDA_ROWS, kdarows.py) records of KDA_Q rows and steps of 5 rows or fewer: the 5-row variant
         against the four kernels and against the KDA_Q-row one, and their times alone
Output: PASS / FAIL lines, "KDACORE ..." lines with the numbers, and "KDA CORE: ALL PASS" or "FAILED: ..."."""
import os
import statistics
import sys
import time
import types

for _k in ("K31_PDL", "K31_I8_PDL", "K31_MXFP4_PAD"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("K31_W8A16_CFG", "/engine/profiles/w8a16-bench.json")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update  # noqa: E402
from vllm.models.kimi_k3.nvidia.ops.recoverssm import (KDARecoverSSMCommitContext, KDARecoverSSMRecords,  # noqa: E402
                                                        kda_recoverssm_verify)
from vllm.third_party.flash_linear_attention.ops.kda import rms_norm_gated  # noqa: E402

from k31_engine import kdacore, w8a16  # noqa: E402

dev = torch.device("cuda")
H, K, LB, EPS = 96, 128, -5.0, 1e-5
# KDA_Q: rows of a verify block, 1 + drafts (default 5; 8: DRAFTS=7, the core's 8-row variant)
Q = int(os.environ.get("KDA_Q", "5"))
DIM, N_IN, HID = H * K, 49376, 7168
PITCH = (N_IN + 127) // 128 * 128
SECTIONS = (os.environ.get("SECTIONS") or "same many chain graph speed").split()
STEPS = int(os.environ.get("CHAIN_STEPS", "64"))
ACC_P = [0.335, 0.233, 0.166, 0.086, 0.180]                 # P(accepted count = 1 .. 5) at 4 drafts
if Q > 5:                                                      # (longer blocks: 0.6 of that, the rest spread to 6 .. Q)
    ACC_P = [0.6 * v for v in ACC_P] + [0.4 / (Q - 5)] * (Q - 5)
fails = []
gen = torch.Generator(device=dev).manual_seed(2612)


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def randn(*s):
    return torch.randn(*s, device=dev, generator=gen)


class Layer:
    """One KDA layer's parameters and a pool of state pages (stored as the server stores them, the page padded)."""

    def __init__(self, slots=4, reqs=4):
        L = 3 + Q - 1
        cst, sst = L * 3 * DIM + 4096, H * K * K + 4096
        self.conv = torch.as_strided(randn(slots * cst).to(torch.bfloat16), (slots, L, 3 * DIM), (cst, 3 * DIM, 1))
        self.state = torch.as_strided(0.1 * randn(slots * sst), (slots, H, K, K), (sst, K * K, K, 1))
        self.conv_w = 0.5 * randn(3 * DIM, 4)
        self.A_log = (torch.rand(H, device=dev, generator=gen) * 2 - 1)
        self.dt_bias = randn(DIM)
        self.fb_w = (1.5 / K ** 0.5 * randn(DIM, K)).to(torch.bfloat16)
        self.fb, self.fb_s = w8a16.quantize(self.fb_w)
        self.nw = (1 + 0.1 * randn(K)).to(torch.bfloat16)
        self.rec = KDARecoverSSMRecords.allocate(reqs, H, Q, K, torch.bfloat16, dev)
        self.rec.correction.zero_()
        self.rec.key_gate.zero_()
        self.core = None

    def twin(self):
        o = object.__new__(Layer)
        o.__dict__.update(self.__dict__)
        o.conv, o.state = (torch.as_strided(torch.zeros(t.shape[0] * t.stride(0), dtype=t.dtype, device=dev), t.shape,
                                            t.stride()) for t in (self.conv, self.state))
        o.conv.copy_(self.conv)
        o.state.copy_(self.state)
        o.rec = types.SimpleNamespace(correction=self.rec.correction.clone(), key_gate=self.rec.key_gate.clone())
        o.core = None
        return o

    def kda(self):
        if self.core is None:
            ops = dict(conv_state=self.conv, state=self.state, conv_weight=self.conv_w, A_log=self.A_log,
                       dt_bias=self.dt_bias, fb=self.fb, fb_s=self.fb_s, norm_weight=self.nw, records=self.rec,
                       lower=LB, eps=EPS, heads=H)
            why = kdacore.Core.check(**ops)
            assert why is None, why
            self.core = kdacore.Core(**ops)
        return self.core


def rows(T):
    """in_proj's output for T rows: q | k | v | output gate | f_a | beta, BF16, rows PITCH apart."""
    p = randn(T, PITCH)
    p[:, 4 * DIM + K:] *= 1.5
    return p.to(torch.bfloat16)


ONES = torch.ones(8, dtype=torch.int32, device=dev)


def stock(lay, p, qsl, slots):
    """The four kernels, as vLLM's KDA forward runs them for verify rows: [T, 12288] BF16."""
    T = p.shape[0]
    mixed, g2 = p[:, :3 * DIM], p[:, 3 * DIM:4 * DIM].unflatten(1, (H, K))
    g1 = w8a16.linear(p[:, 4 * DIM:4 * DIM + K], lay.fb, lay.fb_s).view(1, T, H, K)
    beta = p[:, 4 * DIM + K:4 * DIM + K + H].unsqueeze(0)
    n = slots.shape[0]
    out = torch.empty((1, T, H, K), dtype=torch.bfloat16, device=dev)
    mixed = causal_conv1d_update(mixed, lay.conv.transpose(-1, -2), lay.conv_w, None, activation="silu",
                                 conv_state_indices=slots, num_accepted_tokens=ONES[:n], query_start_loc=qsl,
                                 max_query_len=Q, validate_data=False, out=torch.empty_like(mixed))
    q, k, v = (x.reshape(1, T, H, K) if x.is_contiguous() else x.unflatten(1, (H, K)).unsqueeze(0)
               for x in mixed.split(DIM, dim=-1))
    kda_recoverssm_verify(q=q, k=k, v=v, raw_g=g1, raw_beta=beta, A_log=lay.A_log, dt_bias=lay.dt_bias,
                          lower_bound=LB, checkpoint_state=lay.state, records=lay.rec, query_start_loc=qsl,
                          state_indices=slots, spec_query_len=Q, out=out)
    out.copy_(rms_norm_gated(out, g2, lay.nw, None, "sigmoid", eps=EPS))
    return out.view(T, DIM)


def fused(lay, p, qsl, slots, h0=0, nh=H, pdl=None):
    out = torch.empty((p.shape[0], nh * K), dtype=torch.bfloat16, device=dev)
    lay.kda().launch(p, qsl, slots, out, h0, nh, pdl)
    return out


def steps16(a, b):
    def o(x):
        i = x.contiguous().view(torch.int16).int()
        return torch.where(i < 0, -(i & 0x7FFF), i)
    return (o(a) - o(b)).abs()


def i32(v):
    return torch.tensor(v, dtype=torch.int32, device=dev)


def compare(name, a, b, ref, out, rw, sl, h0, nh):
    """Lay a took the four kernels (ref: all heads), b the core (out: heads h0 .. h0 + nh - 1)."""
    live = sum(rw)
    ro, oo = ref[:live, h0 * K:(h0 + nh) * K], out[:live]
    if sl[0] == 0:
        ro = ro.clone()
        ro[:rw[0]] = 0                                        # (the norm of a null request's zeros)
    d = steps16(oo, ro)
    eq = float((d == 0).float().mean())
    rel = float((oo.float() - ro.float()).abs().max() / ro.float().abs().max())
    check(f"{name}: outputs", eq >= 0.99 and rel < 1e-2,
          f"{100 * eq:.3f}% bit-equal, the rest up to {int(d.max())} BF16 steps (max |diff| / max |value| {rel:.1e})")
    for i, r in enumerate(rw):
        if sl[i] == 0:
            continue
        ka, kb = a.rec.key_gate[i, h0:h0 + nh, :r], b.rec.key_gate[i, h0:h0 + nh, :r]
        ua, ub = a.rec.correction[i, h0:h0 + nh, :r], b.rec.correction[i, h0:h0 + nh, :r]
        er = float((ua - ub).abs().max() / ua.abs().max())
        # The raw gate is f_b_proj's sum of 128 products rounded once to BF16, and the core sums them on the tensor cores in
        # another order than w8a16's GEMM: a few gates in 100,000 are one BF16 step apart, two where the sum nearly cancels.
        # A wrong row or head would move whole rows of 128.
        dkg = steps16(ka, kb)
        nd, mx = int((dkg != 0).sum()), int(dkg.max())
        check(f"{name}: request {i}'s records", mx <= 2 and nd <= 1e-4 * dkg.numel() and er < 1e-4,
              f"keys and gates {100 * float((dkg == 0).float().mean()):.3f}% bit-equal ({nd} differ, up to {mx} BF16 "
              f"steps), corrections max rel {er:.1e}")


def section_same():
    cases = [(f"{Q} rows", [Q], [1], Q, 0, H), (f"3 of {Q} rows", [3], [2], Q, 0, H), ("1 row", [1], [1], 1, 0, H),
             (f"two requests ({Q}, 2 rows)", [Q, 2], [3, 1], Q + 2, 0, H), ("a null request", [2, 3], [0, 1], 5, 0, H),
             ("heads 48-95 alone", [Q], [1], Q, 48, 48)]
    for name, rw, sl, T, h0, nh in cases:
        a = Layer()
        b = a.twin()
        p = rows(T)
        qsl = i32([0] + [sum(rw[:i + 1]) for i in range(len(rw))])
        slots = i32(sl)
        conv0 = b.conv.clone()
        ref = stock(a, p, qsl, slots)
        out = fused(b, p, qsl, slots, h0, nh)
        torch.cuda.synchronize()
        compare(name, a, b, ref, out, rw, sl, h0, nh)
        ch = torch.cat([torch.arange(s * DIM + h0 * K, s * DIM + (h0 + nh) * K, device=dev) for s in range(3)])
        rest = torch.ones(3 * DIM, dtype=torch.bool, device=dev)
        rest[ch] = False
        check(f"{name}: the rolled convolution state", torch.equal(a.conv[:, :, ch], b.conv[:, :, ch])
              and torch.equal(b.conv[:, :, rest], conv0[:, :, rest]), "bit-equal, the other heads' untouched")


def section_many():
    for n in (2, 3, 4):
        r = Q
        T = r * n
        one = Layer(slots=n + 1, reqs=n)
        each = one.twin()
        p, slots = rows(T), i32(list(range(1, n + 1)))
        o1 = fused(one, p, i32(list(range(0, T + 1, r))), slots)
        o2 = torch.cat([fused(each, p[b * r:(b + 1) * r], i32([0, r]), slots[b:b + 1]) for b in range(n)])
        torch.cuda.synchronize()
        check(f"{n} conversations of {r} rows in a call", torch.equal(o1, o2) and torch.equal(one.conv, each.conv),
              f"{int((o1 != o2).sum())} values differ from a call for each, {int((one.conv != each.conv).sum())} in the states")


def ctx_of(lay):
    ns = types.SimpleNamespace(kv_cache=(lay.conv, lay.state), recoverssm_records=lay.rec, A_log=lay.A_log,
                               dt_bias=lay.dt_bias, local_num_heads=H, head_dim=K, gate_lower_bound=LB)
    return KDARecoverSSMCommitContext.create([ns], spec_query_len=Q, max_num_reqs=4, backend="triton")


def section_chain():
    a = Layer()
    a.state.zero_()
    a.conv.zero_()
    b = a.twin()
    ca, cb = ctx_of(a), ctx_of(b)
    qsl, slots = i32([0, Q]), i32([1])
    cdf = torch.tensor(ACC_P).cumsum(0)
    cg = torch.Generator().manual_seed(7)
    worst, eqs, big = 0.0, [], 0
    for i in range(STEPS):
        p = rows(Q)
        oa, ob = stock(a, p, qsl, slots), fused(b, p, qsl, slots)
        d = steps16(oa, ob)
        eqs.append(float((d == 0).float().mean()))
        big = max(big, int(d.max()))
        c = 1 + int((torch.rand(1, generator=cg) * cdf[-1] > cdf).sum())
        for x in (ca, cb):
            x.commit(i32([c]), slots, qsl)
        sa, sb = a.state[1].double(), b.state[1].double()
        worst = max(worst, float((sa - sb).norm() / sa.norm().clamp_min(1e-30)))
    rel = float((a.state[1].double() - b.state[1].double()).abs().max() / a.state[1].double().abs().max())
    check(f"{STEPS} closed-loop steps: the states", worst < 3e-5,
          f"apart by at most {worst:.1e} (relative norm; max element {rel:.1e} at the end); outputs "
          f"{100 * statistics.mean(eqs):.3f}% bit-equal on average (least {100 * min(eqs):.3f}%), up to {big} BF16 steps; "
          f"convolution states equal {torch.equal(a.conv[1], b.conv[1])}")


def section_graph():
    a = Layer()
    b = a.twin()
    qsl, slots = i32([0, Q]), i32([1])
    p = rows(Q)
    buf = p.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fused(b, buf, qsl, slots)
    ok = True
    for i in range(5):
        p = rows(Q)
        n = Q if i % 2 == 0 else 3                            # (a graph of Q rows replays 1-Q)
        qsl[1] = n
        b.conv.copy_(a.conv)
        buf.copy_(p)
        g.replay()
        torch.cuda.synchronize()
        e = fused(a, p, qsl, slots)
        torch.cuda.synchronize()
        ok &= torch.equal(out[:n], e[:n]) and torch.equal(a.conv, b.conv) and \
            torch.equal(a.rec.correction[0, :, :n], b.rec.correction[0, :, :n]) and \
            torch.equal(a.rec.key_gate[0, :, :n], b.rec.key_gate[0, :, :n])
    qsl[1] = Q
    check(f"5 graph replays ({Q} and 3 rows) = the eager runs, bit for bit", ok)


def time_graph(body, calls, reps=30):
    body()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0 / calls)
    return statistics.median(ts), g


def section_speed():
    from k31_engine import mxfp4dg, w8i
    lays = []
    for _ in range(6):
        lay = Layer(slots=5, reqs=4)
        lay.q4, lay.sf4 = mxfp4dg.prepare((0.02 * randn(N_IN, HID)).to(torch.bfloat16))
        lay.o = w8i.I8W((0.02 * randn(HID, DIM)).to(torch.bfloat16))
        lay.y = torch.empty((Q, HID), dtype=torch.bfloat16, device=dev)
        torch.cuda.empty_cache()
        lays.append(lay)
    x, fix = (0.5 * randn(Q, HID)).to(torch.bfloat16), (0.5 * randn(Q, DIM)).to(torch.bfloat16)
    q, s = i32([0, Q]), i32([1])
    arms = {"no core": lambda i, p: fix, "four kernels": lambda i, p: stock(lays[i], p, q, s),
            "kda core": lambda i, p: fused(lays[i], p, q, s),
            "kda core, no programmatic launch": lambda i, p: fused(lays[i], p, q, s, pdl=False)}
    calls, res = 24, {n: [] for n in arms}

    def chain(core):
        for c in range(calls):
            lay = lays[c % 6]
            lay.o(core(c % 6, mxfp4dg.linear(x, lay.q4, lay.sf4, N_IN)), lay.y)
    for _ in range(3):
        for n, core in arms.items():
            res[n].append(time_graph(lambda core=core: chain(core), calls)[0])
    base = statistics.median(res["no core"])
    for n, t in res.items():
        m = statistics.median(t)
        print(f"KDACORE chain in_proj -> {n} -> o_proj: {m:.2f} us per call ({', '.join(f'{v:.2f}' for v in t)}); the core "
              f"{m - base:+.2f} us", flush=True)
    c4, c1 = (statistics.median(res[n]) - base for n in ("four kernels", "kda core"))
    check("the core saves 8 us or more per layer against the four kernels", c4 - c1 >= 8.0,
          f"four kernels {c4:.2f} us, kda core {c1:.2f} us, saved {c4 - c1:.2f}")


def section_bound():
    """K31_KDA_ROWS: in records of Q rows, a step of r <= 5 rows on the 5-row variant (kdarows.q_for) against the Q-row one."""
    from k31_engine import kdarows
    if Q <= 5:
        check("bound: needs KDA_Q above 5 (8: the records of DRAFTS=7)", False)
        return
    for r, n in ((5, 1), (4, 2), (5, 3), (5, 4), (1, 1)):
        name = f"bound: {n} x {r} rows"
        T = r * n
        qsl, slots = i32(list(range(0, T + 1, r))), i32(list(range(1, n + 1)))
        a = Layer(slots=n + 1, reqs=n)
        b, c = a.twin(), a.twin()
        p = rows(T)
        ref = stock(a, p, qsl, slots)
        ob, oc = (torch.empty((T, DIM), dtype=torch.bfloat16, device=dev) for _ in range(2))
        b.kda().launch(p, qsl, slots, ob, rows=r)              # the variant of max(r, 5) rows
        c.kda().launch(p, qsl, slots, oc)                      # the Q-row variant (no bound)
        torch.cuda.synchronize()
        compare(f"{name}: the {kdarows.q_for(Q, r)}-row variant", a, b, ref, ob, [r] * n, list(range(1, n + 1)), 0, H)
        check(f"{name}: its convolution state", torch.equal(a.conv, b.conv))
        print(f"KDACORE bound: {n} x {r} rows: the 5-row and {Q}-row variants' outputs {100 * float((ob == oc).float().mean()):.3f}% "
              f"equal, up to {int(steps16(ob, oc).max())} BF16 steps", flush=True)
        t = [time_graph(lambda rr=rr: [b.kda().launch(p, qsl, slots, ob, rows=rr) for _ in range(24)], 24, reps=15)[0] for rr in (r, None)]
        print(f"KDACORE bound, the core alone: {n} x {r} rows: the {kdarows.q_for(Q, r)}-row variant {t[0]:.2f} us a call, the "
              f"{Q}-row {t[1]:.2f}", flush=True)
        del a, b, c
        torch.cuda.empty_cache()


if __name__ == "__main__":
    t0 = time.time()
    for sec in SECTIONS:
        globals()[f"section_{sec}"]()
        print(f"-- {sec} done at {time.time() - t0:.0f} s; GPU memory "
              f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
    print("KDA CORE: " + ("ALL PASS" if not fails else "FAILED: " + ", ".join(fails)), flush=True)
    sys.exit(1 if fails else 0)
