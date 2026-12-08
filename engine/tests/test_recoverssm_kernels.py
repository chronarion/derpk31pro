"""KDA speculative step: vLLM's RecoverSSM path (one checkpoint, commit after sampling; --use-replayssm) against
per-row state slots, kernel by kernel, on the GB300. No model, no server (about 3 GiB of HBM, 2-4 minutes with a cold
Triton cache).
   engine/tests/run_unit.sh rssm test_recoverssm_kernels.py [SECTIONS="state align"] [CHAIN_STEPS=500]
   K31_TEST_CPU_STANDIN=1 K31_TEST_H=4 python3 -I test_recoverssm_kernels.py     (the test's own logic on CPU, against
       the plain-torch stand-ins of recoverssm_standins.py; graph and bench need a GPU and are left out)

Arms, all on the same inputs at Kimi K3.1's shapes (96 heads x 128 x 128 FP32 state, BF16 activations, FP32 width-4
convolution weights, 4 drafts, gate lower bound -5):
  N  vLLM's native speculative kernel: causal_conv1d_update + fused_recurrent_kda, the state after row t stored in
     slot t, the next step starting from slot[accepted - 1]
  F  FlashInfer's packed fused kernel, what the engine runs today for a batch of decode rows only
     (flashinfer.packed_fused_kda_decode): the same slots, the convolution, the recurrence and the gated norm in one
     kernel
  R  RecoverSSM as --use-replayssm runs it with an FP32 state: causal_conv1d_update + kda_recoverssm_verify (the
     checkpoint is not written), then KDARecoverSSMCommitContext.commit with the accepted count
  D  a float64 reference of the recurrence from the same BF16 q / k / v (torch)

Sections (SECTIONS, default "state chain align graph strided bench"):
  state    one step from a state that has seen tokens, every accepted count c = 0..5 (0: nothing may change; 1: every
           draft rejected; 5: all four accepted and the bonus token), requests of 5, 5 and 3 rows: R's committed state
           against N's and F's slot c - 1 and against D; the convolution history after R's commit against N's window
           (bit for bit); R's verify outputs and q / k / v against N's; a null request
  chain    CHAIN_STEPS steps (2,000; 200 on CPU) with accepted counts drawn at the measured rates, each arm on its own
           state: drift of R against N and F, the native kernel's error against D, the convolution outputs of N and R
           equal bit for bit throughout.
  align    prefix-cache mode: a block table with a column per 16,384 tokens; every start from 6 below a boundary to
           the boundary itself (and one more block), 5 / 2 / 1 rows, every accepted count (64 cases): the final state
           in the column of the last accepted token, the boundary state in the boundary's column when the accepted
           rows reach it, and no other slot of the pool changed
  graph    convolution + verify captured in a CUDA graph and replayed with new inputs in the same buffers: equal to the
           eager run bit for bit (outputs and records)
  strided  inputs as the engine's projection hands them over (q|k|v a column slice of a wider row, beta a strided
           column slice): equal to the contiguous run bit for bit
  bench    GPU microseconds per launch inside a CUDA graph at 1, 2 and 4 requests of 5 rows: convolution, verify,
           commit of one layer (R); the native kernel (N); the packed kernel (F). Informational.
PASS needs: R against N at most TOL_STATE (2e-6; float32 rounding gives about 1e-7), N and R against D at most TOL_F64
(2e-6), the convolution checks equal bit for bit, align exact, graph and strided equal bit for bit. R against F is
reported and only has to be explained by F's own error: per row, R-F <= 1.5 x (F-D) + TOL_STATE. FlashInfer's packed
kernel (today's draft verify) is the least exact of the three: on the GB300 its state sits up to ~2e-5 (relative) from
float64 where N and R sit ~1e-7 from it. Moving from F to RecoverSSM therefore moves the state by about F's own error,
~2e-5 relative, far below BF16's resolution (the layer's outputs are BF16); the KLD screen against 1.6 is the
end-to-end check of that.
Output: a line per check, "SECTION <name>: PASS|FAIL ..." per section, one "BENCH us ..." line, and at the end
"RECOVERSSM KERNELS: ALL PASS" or "RECOVERSSM KERNELS: FAILED: <checks>". Exit 0 / 1. OUT=<file>: the numbers as JSON.
"""
import json
import os
import sys
import time
import traceback
import types

import torch

CPU = os.environ.get("K31_TEST_CPU_STANDIN") == "1"
dev = torch.device("cpu" if CPU else "cuda")
torch.manual_seed(18)
H, K, V, W, NSPEC = int(os.environ.get("K31_TEST_H", "96")), 128, 128, 4, 4
Q = NSPEC + 1
DIM = 3 * H * K                 # packed q | k | v channels
CLEN = W - 1 + NSPEC            # convolution state length with 4 drafts
LB = -5.0
BS = 16384
SECTIONS = (os.environ.get("SECTIONS") or "state chain align graph strided bench").split()
if CPU:
    SECTIONS = [s_ for s_ in SECTIONS if s_ not in ("graph", "bench")]
TOL_STATE = float(os.environ.get("TOL_STATE", "2e-6"))
TOL_F64 = float(os.environ.get("TOL_F64", "2e-6"))
ACC_P = [0.335, 0.233, 0.166, 0.086, 0.180]     # P(c = 1..5) at per-position acceptance 0.665 / 0.432 / 0.266 / 0.180
FAIL, RES = [], {}

if CPU:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from recoverssm_standins import (KDARecoverSSMCommitContext, KDARecoverSSMRecords,   # noqa: E402
                                     causal_conv1d_update, fused_recurrent_kda, kda_recoverssm_verify)
    packed_fused_kda_decode = None
    print("INFO CPU stand-ins: this run checks the test's own logic, not vLLM's kernels", flush=True)
else:
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update          # noqa: E402
    from vllm.models.kimi_k3.nvidia.ops.recoverssm import (KDARecoverSSMCommitContext,          # noqa: E402
                                                            KDARecoverSSMRecords, kda_recoverssm_verify)
    from vllm.models.kimi_k3.nvidia.ops.third_party.kda import fused_recurrent_kda               # noqa: E402
    try:
        from flashinfer import packed_fused_kda_decode
    except Exception as ex:                               # noqa: BLE001
        packed_fused_kda_decode = None
        print(f"INFO no FlashInfer packed kernel here ({type(ex).__name__}: {ex}): arm F is left out", flush=True)
    import vllm
    print(f"INFO {torch.cuda.get_device_name(0)}, torch {torch.__version__}, vLLM {vllm.__version__}, heads {H}",
          flush=True)


def sync():
    if not CPU:
        torch.cuda.synchronize()


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


class Pool:
    """A small KV pool for one KDA layer: SLOTS state pages (slot 0 = the null block), convolution states stored
    (slots, state_len, dim) as the server stores them."""

    def __init__(self, slots, reqs=4):
        self.conv = torch.zeros(slots, CLEN, DIM, dtype=torch.bfloat16, device=dev)
        self.state = torch.zeros(slots, H, V, K, dtype=torch.float32, device=dev)
        self.records = KDARecoverSSMRecords.allocate(reqs, H, Q, K, torch.bfloat16, dev)

    def clone_from(self, other):
        self.conv.copy_(other.conv)
        self.state.copy_(other.state)

    def conv_view(self):
        return self.conv.transpose(-1, -2)               # the kernels take (..., dim, state_len)


class Params:
    def __init__(self):
        self.A_log = torch.empty(H, dtype=torch.float32, device=dev).uniform_(-1.0, 1.0)
        self.dt_bias = torch.randn(H * K, dtype=torch.float32, device=dev)
        self.conv_w = torch.randn(DIM, W, dtype=torch.float32, device=dev) * 0.5      # conv1d.weight.view(dim, width)
        self.decode_w = self.conv_w.view(3, H * K, W).transpose(1, 2).contiguous()    # the packed kernel's [3, W, HK]
        self.norm_w = torch.ones(K, dtype=torch.float32, device=dev)


def inputs(T, scale=1.0):
    x = (torch.randn(T, DIM, device=dev) * scale).to(torch.bfloat16)
    g = (torch.randn(1, T, H, K, device=dev) * 1.5).to(torch.bfloat16)
    b = (torch.randn(1, T, H, device=dev) * 1.5).to(torch.bfloat16)
    g2 = torch.randn(T, H, K, device=dev).to(torch.bfloat16)
    return x, g, b, g2


def qsl_of(lens):
    out = torch.zeros(len(lens) + 1, dtype=torch.int32, device=dev)
    out[1:] = torch.tensor(lens, dtype=torch.int32, device=dev).cumsum(0)
    return out


def conv_step(pool, P, x, slot0, na, qsl):
    return causal_conv1d_update(x, pool.conv_view(), P.conv_w, None, activation="silu", conv_state_indices=slot0,
                                num_accepted_tokens=na, query_start_loc=qsl, max_query_len=Q, validate_data=False,
                                out=torch.empty(x.shape, dtype=x.dtype, device=dev))


def split(qkv):
    return tuple(t.reshape(1, qkv.shape[0], H, K) for t in qkv.split(H * K, dim=-1))


def run_N(pool, P, x, g, b, slots, na, qsl):
    """slots [B, Q] int32; na [B] = the previous step's accepted count. Returns (out before the norm, q, k, v)."""
    qkv = conv_step(pool, P, x, slots[:, 0].contiguous(), na, qsl)
    q, k, v = split(qkv)
    out = torch.empty(1, x.shape[0], H, V, dtype=torch.bfloat16, device=dev)
    fused_recurrent_kda(q=q, k=k, v=v, raw_g=g, raw_beta=b, A_log=P.A_log, dt_bias=P.dt_bias, lower_bound=LB,
                        initial_state=pool.state, cu_seqlens=qsl, ssm_state_indices=slots, num_accepted_tokens=na,
                        out=out)
    return out, q, k, v


def run_F(pool, P, x, g, b, g2, slots, na, qsl):
    out = torch.empty(1, x.shape[0], H, V, dtype=torch.bfloat16, device=dev)
    packed_fused_kda_decode(x=x, weight=P.decode_w, conv_state=pool.conv_view(), raw_gate=g, raw_beta=b,
                            A_log=P.A_log, dt_bias=P.dt_bias, state_indices=slots, query_start_loc=qsl,
                            num_accepted_tokens=na, state=pool.state, output_gate=g2, norm_weight=P.norm_w,
                            lower_bound=LB, norm_eps=1e-5, output=out)
    return out


ONES = torch.ones(64, dtype=torch.int32, device=dev)


def run_R_verify(pool, P, x, g, b, slot0, qsl):
    qkv = conv_step(pool, P, x, slot0, ONES[: slot0.shape[0]], qsl)
    q, k, v = split(qkv)
    out = torch.empty(1, x.shape[0], H, V, dtype=torch.bfloat16, device=dev)
    kda_recoverssm_verify(q=q, k=k, v=v, raw_g=g, raw_beta=b, A_log=P.A_log, dt_bias=P.dt_bias, lower_bound=LB,
                          checkpoint_state=pool.state, records=pool.records, query_start_loc=qsl,
                          state_indices=slot0, spec_query_len=Q, out=out)
    return out, q, k, v


def context(pool, P, reqs=4):
    layer = types.SimpleNamespace(kv_cache=(pool.conv, pool.state), recoverssm_records=pool.records, A_log=P.A_log,
                                  dt_bias=P.dt_bias, local_num_heads=H, head_dim=K, gate_lower_bound=LB)
    return KDARecoverSSMCommitContext.create([layer], spec_query_len=Q, max_num_reqs=reqs, backend="triton")


def ref64(S0, q, k, v, g, b, P, lo, n):
    """The recurrence in float64 for rows lo .. lo + n - 1 of one request; the state after each row."""
    S = S0.double()
    A = P.A_log.double().exp()[:, None]
    bias = P.dt_bias.double().view(H, K)
    out = []
    for t in range(lo, lo + n):
        kk = k[0, t].double()
        kn = kk / (kk.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt()
        gate = LB * torch.sigmoid(A * (g[0, t].double() + bias))
        S = S * gate.exp()[:, None, :]
        u = (v[0, t].double() - (S * kn[:, None, :]).sum(-1)) * torch.sigmoid(b[0, t].double())[:, None]
        S = S + u[:, :, None] * kn[:, None, :]
        out.append(S)
    return out


def warm_state(pool, P, slot, steps=24):
    """A state and a convolution history that have seen tokens: `steps` native steps of 5 rows, every row's state into
    slot `slot`; the convolution window is then moved to offset 0 (the form a committed or cached state has), so a
    step from it starts with accepted = 1 in every arm."""
    sl = torch.full((1, Q), slot, dtype=torch.int32, device=dev)
    qsl = qsl_of([Q])
    na = ONES[:1].clone()
    for _ in range(steps):
        x, g, b, _ = inputs(Q)
        run_N(pool, P, x, g, b, sl, na, qsl)
        na = torch.full((1,), Q, dtype=torch.int32, device=dev)
    pool.conv[slot, : W - 1] = pool.conv[slot, Q - 1: Q - 1 + W - 1].clone()
    sync()


# ------------------------------------------------------------------------------------------------------------ state
def sec_state():
    P = Params()
    base = Pool(32)
    for r in range(3):
        warm_state(base, P, 1 + r * 8)
    lens = [5, 5, 3]                                             # two full windows and a request with two drafts
    qsl = qsl_of(lens)
    T = sum(lens)
    x, g, b, g2 = inputs(T)
    slotsN = torch.tensor([[1 + r * 8 + t for t in range(Q)] for r in range(3)], dtype=torch.int32, device=dev)
    na1 = ONES[:3].clone()
    pn = Pool(32)
    pn.clone_from(base)
    outN, q, k, v = run_N(pn, P, x, g, b, slotsN, na1, qsl)
    pf = None
    if packed_fused_kda_decode is not None:
        pf = Pool(32)
        pf.clone_from(base)
        try:
            run_F(pf, P, x, g, b, g2, slotsN, na1, qsl)
            sync()
        except Exception as ex:                               # noqa: BLE001
            print(f"INFO arm F did not run ({type(ex).__name__}: {str(ex)[:200]})", flush=True)
            pf = None
    worst = {"RN": 0.0, "RF": 0.0, "NF": 0.0, "N64": 0.0, "R64": 0.0, "F64": 0.0}
    rows, conv_bad = [], 0
    for c in range(0, Q + 1):
        pr = Pool(32)
        pr.clone_from(base)
        slot0 = slotsN[:, 0].contiguous()
        outR, qr, kr, vr = run_R_verify(pr, P, x, g, b, slot0, qsl)
        if c == 0:
            sync()
            check("state: the verify leaves the checkpoint as it was", torch.equal(pr.state, base.state))
            check("state: the verify's q / k / v equal the native path's (the same convolution)",
                  torch.equal(qr, q) and torch.equal(kr, k) and torch.equal(vr, v))
            d = (outR.view(torch.int16) != outN.view(torch.int16)).float().mean().item()
            RES["out_mismatch_share"] = d
            check("state: verify outputs against the native kernel's (BF16, before the norm): at most 0.5% of the "
                  "elements differ", d <= 5e-3, f"({100 * d:.4f}% differ)")
        ctx = context(pr, P)
        acc = torch.tensor([min(c, n) for n in lens], dtype=torch.int32, device=dev)
        before_conv = pr.conv.clone()
        ctx.commit(acc, slot0, qsl)
        sync()
        if c == 0:
            check("state: c = 0 commits nothing (state and convolution state unchanged)",
                  torch.equal(pr.state, base.state) and torch.equal(pr.conv, before_conv))
            continue
        for r, n in enumerate(lens):
            cc = min(c, n)
            lo = int(qsl[r])
            got = pr.state[slot0[r]]
            want = pn.state[slotsN[r, cc - 1]]
            t64 = ref64(base.state[slot0[r]], q, k, v, g, b, P, lo, cc)[-1]
            e = {"RN": rel(got, want), "N64": rel(want, t64), "R64": rel(got, t64)}
            if pf is not None:
                e["RF"] = rel(got, pf.state[slotsN[r, cc - 1]])
                e["NF"] = rel(pf.state[slotsN[r, cc - 1]], want)
                e["F64"] = rel(pf.state[slotsN[r, cc - 1]], t64)
            for kk_, vv_ in e.items():
                worst[kk_] = max(worst[kk_], vv_)
            diff = (got != want).float().mean().item()
            rows.append((c, r, cc, e, diff))
            # the convolution history after the commit = the native window at offset cc - 1 (3 entries)
            if not torch.equal(pr.conv[slot0[r], : W - 1], pn.conv[slotsN[r, 0], cc - 1: cc - 1 + W - 1]):
                conv_bad += 1
                print(f"  convolution history after the commit differs: c={c} request {r}", flush=True)
    for c, r, cc, e, diff in rows:
        print(f"  c={c} request {r} (rows {cc}): " + " ".join(f"{a}={b_:.2e}" for a, b_ in e.items())
              + f"  elements differing R vs N {100 * diff:.1f}%", flush=True)
    RES["state_worst"] = worst
    RES["state_rows"] = [{"c": c, "request": r, "rows": cc, **e, "differ": diff} for c, r, cc, e, diff in rows]
    check("state: the convolution history after every commit equals the native window (bit for bit)", conv_bad == 0,
          f"({conv_bad} differ)")
    check(f"state: R against N <= {TOL_STATE:g}", worst["RN"] <= TOL_STATE, f"(worst {worst['RN']:.2e})")
    check(f"state: N and R against float64 <= {TOL_F64:g}", max(worst["N64"], worst["R64"]) <= TOL_F64,
          f"(N {worst['N64']:.2e}, R {worst['R64']:.2e})")
    if pf is not None:
        # F (FlashInfer's packed kernel) is judged by float64, not used as the reference: where R differs from F, F's
        # own distance to float64 has to account for it (see the docstring)
        unexplained = [(c, r, e["RF"], e["F64"]) for c, r, cc, e, diff in rows
                       if "RF" in e and e["RF"] > 1.5 * e["F64"] + TOL_STATE]
        print(f"INFO state: R against F worst {worst['RF']:.2e}, F against float64 worst {worst['F64']:.2e}, N against "
              f"F worst {worst['NF']:.2e} (N and R against float64: {worst['N64']:.2e}, {worst['R64']:.2e})",
              flush=True)
        check(f"state: R against F explained by F's own error (per row R-F <= 1.5 x F-f64 + {TOL_STATE:g})",
              not unexplained, f"(R-F {worst['RF']:.2e}, F-f64 {worst['F64']:.2e}; rows over: "
              + (", ".join(f"c={c} request {r}: {a:.2e} vs F-f64 {b:.2e}" for c, r, a, b in unexplained[:4]) or "none")
              + ")")
    # a null request: state index 0 gives zero outputs and commits nothing
    pr = Pool(32)
    pr.clone_from(base)
    slot0 = torch.tensor([1, 0], dtype=torch.int32, device=dev)
    qsl2 = qsl_of([5, 5])
    x2, g_2, b2, _ = inputs(10)
    o2, *_ = run_R_verify(pr, P, x2, g_2, b2, slot0, qsl2)
    snap = pr.state.clone()
    context(pr, P).commit(torch.tensor([3, 3], dtype=torch.int32, device=dev), slot0, qsl2)
    sync()
    snap[1] = pr.state[1]
    check("state: a null request (state index 0) gets zero outputs and commits nothing",
          bool((o2[0, 5:] == 0).all()) and torch.equal(pr.state, snap))


# ------------------------------------------------------------------------------------------------------------ chain
def sec_chain():
    P = Params()
    steps = int(os.environ.get("CHAIN_STEPS", "200" if CPU else "2000"))
    pn, pr = Pool(16, 1), Pool(16, 1)
    pf = Pool(16, 1) if packed_fused_kda_decode is not None else None
    slotsN = torch.arange(1, 1 + Q, dtype=torch.int32, device=dev).view(1, Q)
    slot0 = slotsN[:, 0].contiguous()
    ctx = context(pr, P, 1)
    qsl = qsl_of([Q])
    gen = torch.Generator(device="cpu").manual_seed(7)
    na = ONES[:1].clone()
    conv_equal, worst_step, marks = True, 0.0, {}
    for s in range(1, steps + 1):
        x, g, b, g2 = inputs(Q)
        c = int(torch.multinomial(torch.tensor(ACC_P), 1, generator=gen)) + 1
        startN = pn.state[slotsN[0, int(na[0]) - 1]].clone()
        outN, qn, kn, vn = run_N(pn, P, x, g, b, slotsN, na, qsl)
        outR, qr, kr, vr = run_R_verify(pr, P, x, g, b, slot0, qsl)
        conv_equal = conv_equal and torch.equal(qn, qr) and torch.equal(kn, kr) and torch.equal(vn, vr)
        if pf is not None:
            try:
                run_F(pf, P, x, g, b, g2, slotsN, na, qsl)
            except Exception as ex:                           # noqa: BLE001
                print(f"INFO arm F stopped at step {s} ({type(ex).__name__}: {str(ex)[:160]})", flush=True)
                pf = None
        acc = torch.tensor([c], dtype=torch.int32, device=dev)
        ctx.commit(acc, slot0, qsl)
        if s % 50 == 0:
            t64 = ref64(startN, qn, kn, vn, g, b, P, 0, c)[-1]
            worst_step = max(worst_step, rel(pn.state[slotsN[0, c - 1]], t64))
        na = acc
        if s in (10, 100, 500, 1000, steps):
            d = {"RN": rel(pr.state[slot0[0]], pn.state[slotsN[0, c - 1]])}
            if pf is not None:
                d["RF"] = rel(pr.state[slot0[0]], pf.state[slotsN[0, c - 1]])
                d["NF"] = rel(pf.state[slotsN[0, c - 1]], pn.state[slotsN[0, c - 1]])
            marks[s] = d
            print(f"  chain step {s}: " + " ".join(f"{a}={b_:.2e}" for a, b_ in d.items()), flush=True)
    RES["chain"] = marks
    check("chain: the convolution outputs of N and R stay equal bit for bit over the chain", conv_equal)
    last = marks[steps]
    check("chain: R against N after the chain <= 1e-4 (drift bounded; float32 rounding per step)", last["RN"] <= 1e-4,
          f"({last})")
    check(f"chain: the native kernel against float64 per step <= {TOL_F64:g}", worst_step <= TOL_F64,
          f"(worst {worst_step:.2e})")


# ------------------------------------------------------------------------------------------------------------ align
def sec_align():
    P = Params()
    base = Pool(32, 1)
    warm_state(base, P, 5)
    table = torch.tensor([[5, 9, 13, 17]], dtype=torch.int32, device=dev)     # the request's state column per block
    ok, cases = True, 0
    for start in list(range(BS - 6, BS + 1)) + [2 * BS - 2]:
        for qlen in (5, 2, 1):
            for c in range(1, qlen + 1):
                cases += 1
                pr, pn = Pool(32, 1), Pool(32, 1)
                col_run = (start + qlen - 1) // BS                       # the column the step runs in (copied there)
                pr.clone_from(base)
                pr.state[table[0, col_run]] = base.state[5]
                pr.conv[table[0, col_run]] = base.conv[5]
                pn.clone_from(pr)
                x, g, b, _ = inputs(qlen)
                qsl = qsl_of([qlen])
                slot0 = table[:, col_run].contiguous()
                slotsN = torch.tensor([[int(slot0[0])] + [20 + t for t in range(1, Q)]], dtype=torch.int32, device=dev)
                run_N(pn, P, x, g, b, slotsN, ONES[:1], qsl)
                want = [pn.state[slotsN[0, t]] for t in range(qlen)]      # the state after row t
                win = pn.conv[slot0[0]]                                   # the native window: history, then the rows
                run_R_verify(pr, P, x, g, b, slot0, qsl)
                before, before_conv = pr.state.clone(), pr.conv.clone()
                ncomp = torch.tensor([start], dtype=torch.int32, device=dev)
                context(pr, P, 1).commit(torch.tensor([c], dtype=torch.int32, device=dev), slot0, qsl,
                                         block_table=table, num_computed_tokens=ncomp, mamba_block_size=BS)
                sync()
                fcol = (start + c - 1) // BS
                nb = (start // BS + 1) * BS
                expect = {int(table[0, fcol]): c - 1}
                if start + c >= nb:
                    expect[int(table[0, nb // BS - 1])] = nb - start - 1
                tag = f"align start={start} rows={qlen} c={c}"
                for s_ in range(pr.state.shape[0]):
                    if s_ in expect:
                        t = expect[s_]
                        e = rel(pr.state[s_], want[t])
                        if e > TOL_STATE:
                            ok = False
                            print(f"  {tag}: state slot {s_} off by {e:.2e}", flush=True)
                        if not torch.equal(pr.conv[s_, : W - 1], win[t: t + W - 1]):
                            ok = False
                            print(f"  {tag}: convolution history of slot {s_} is not the window after row {t}",
                                  flush=True)
                    else:
                        if not torch.equal(pr.state[s_], before[s_]):
                            ok = False
                            print(f"  {tag}: state slot {s_} changed and should not have", flush=True)
                        if not torch.equal(pr.conv[s_], before_conv[s_]):
                            ok = False
                            print(f"  {tag}: convolution slot {s_} changed and should not have", flush=True)
    RES["align_cases"] = cases
    check(f"align: final and boundary states (and their convolution histories) in the right columns for every start "
          f"and accepted count, nothing else written ({cases} cases)", ok)


# ------------------------------------------------------------------------------------------------------------ graph
def sec_graph():
    P = Params()
    pool, ref = Pool(16, 2), Pool(16, 2)
    warm_state(pool, P, 1)
    warm_state(pool, P, 2)
    ref.clone_from(pool)
    T = 10
    qsl = qsl_of([5, 5])
    slot0 = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    bx, bg, bb, _ = inputs(T)
    outg = torch.empty(1, T, H, V, dtype=torch.bfloat16, device=dev)

    def body(pool_):
        qkv = causal_conv1d_update(bx, pool_.conv_view(), P.conv_w, None, activation="silu",
                                   conv_state_indices=slot0, num_accepted_tokens=ONES[:2], query_start_loc=qsl,
                                   max_query_len=Q, validate_data=False, out=torch.empty_like(bx))
        q, k, v = split(qkv)
        kda_recoverssm_verify(q=q, k=k, v=v, raw_g=bg, raw_beta=bb, A_log=P.A_log, dt_bias=P.dt_bias, lower_bound=LB,
                              checkpoint_state=pool_.state, records=pool_.records, query_start_loc=qsl,
                              state_indices=slot0, spec_query_len=Q, out=outg)
    body(pool)                                               # compile outside the capture
    sync()
    pool.clone_from(ref)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body(pool)
    same = True
    for _ in range(3):
        x, g, b, _ = inputs(T)
        bx.copy_(x)
        bg.copy_(g)
        bb.copy_(b)
        pool.clone_from(ref)
        graph.replay()
        sync()
        got, corr = outg.clone(), pool.records.correction.clone()
        pool.clone_from(ref)
        body(pool)
        sync()
        same = same and torch.equal(got, outg) and torch.equal(corr, pool.records.correction)
    check("graph: convolution + verify replayed from a CUDA graph equal the eager run (outputs and records, bit for "
          "bit)", same)


# ---------------------------------------------------------------------------------------------------------- strided
def sec_strided():
    P = Params()
    pa, pb = Pool(8, 1), Pool(8, 1)
    warm_state(pa, P, 1)
    pb.clone_from(pa)
    qsl = qsl_of([5])
    slot0 = torch.tensor([1], dtype=torch.int32, device=dev)
    x, g, b, _ = inputs(5)
    wide = torch.randn(5, 4 * H * K + K + H + 32, device=dev).to(torch.bfloat16)   # the projection's padded row
    wide[:, :DIM] = x
    wide[:, 4 * H * K + K: 4 * H * K + K + H] = b[0]
    xs = wide[:, :DIM]
    bs_ = wide[:, 4 * H * K + K: 4 * H * K + K + H].unsqueeze(0)
    oa, *_ = run_R_verify(pa, P, x, g, b, slot0, qsl)
    ob, *_ = run_R_verify(pb, P, xs, g, bs_, slot0, qsl)
    sync()
    check("strided: row-strided q|k|v and beta give the same outputs and records as contiguous ones",
          torch.equal(oa, ob) and torch.equal(pa.records.correction, pb.records.correction)
          and torch.equal(pa.conv, pb.conv))


# ------------------------------------------------------------------------------------------------------------ bench
def sec_bench():
    P = Params()

    def timeit(f, reps=50, replays=5):
        """GPU microseconds per launch inside a CUDA graph of `reps` launches (no host launch overhead)."""
        f()
        sync()
        try:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(reps):
                    f()
            graph.replay()
            sync()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(replays):
                graph.replay()
            e1.record()
            sync()
            return 1e3 * e0.elapsed_time(e1) / (reps * replays)
        except Exception as ex:                               # noqa: BLE001 (a kernel that cannot be captured: eager)
            sync()
            t = time.perf_counter()
            for _ in range(200):
                f()
            sync()
            print(f"  (eager timing, launch overhead included: {type(ex).__name__})", flush=True)
            return 1e6 * (time.perf_counter() - t) / 200

    bench = {}
    for B in (1, 2, 4):
        pool = Pool(8 + 6 * B, B)
        for r in range(B):
            warm_state(pool, P, 1 + r * 6, steps=4)
        qsl = qsl_of([Q] * B)
        x, g, b, g2 = inputs(Q * B)
        slotsN = torch.tensor([[1 + r * 6 + t for t in range(Q)] for r in range(B)], dtype=torch.int32, device=dev)
        slot0 = slotsN[:, 0].contiguous()
        ctx = context(pool, P, B)
        acc = torch.full((B,), 3, dtype=torch.int32, device=dev)
        q, k, v = split(conv_step(pool, P, x, slot0, ONES[:B], qsl))
        out = torch.empty(1, Q * B, H, V, dtype=torch.bfloat16, device=dev)
        row = {
            "conv": timeit(lambda: conv_step(pool, P, x, slot0, ONES[:B], qsl)),
            "verify": timeit(lambda: kda_recoverssm_verify(
                q=q, k=k, v=v, raw_g=g, raw_beta=b, A_log=P.A_log, dt_bias=P.dt_bias, lower_bound=LB,
                checkpoint_state=pool.state, records=pool.records, query_start_loc=qsl, state_indices=slot0,
                spec_query_len=Q, out=out)),
            "commit": timeit(lambda: ctx.commit(acc, slot0, qsl)),
            "native": timeit(lambda: fused_recurrent_kda(
                q=q, k=k, v=v, raw_g=g, raw_beta=b, A_log=P.A_log, dt_bias=P.dt_bias, lower_bound=LB,
                initial_state=pool.state, cu_seqlens=qsl, ssm_state_indices=slotsN, num_accepted_tokens=ONES[:B],
                out=out)),
        }
        if packed_fused_kda_decode is not None:
            try:
                row["packed"] = timeit(lambda: run_F(pool, P, x, g, b, g2, slotsN, ONES[:B], qsl))
            except Exception as ex:                           # noqa: BLE001
                row["packed"] = f"{type(ex).__name__}"
        bench[B] = row
        print(f"  bench {B} request(s) x 5 rows, GPU us per launch: "
              + ", ".join(f"{a} {b_:.1f}" if isinstance(b_, float) else f"{a} {b_}" for a, b_ in row.items()),
              flush=True)
    RES["bench_us"] = bench
    cell = lambda a, v_: f"{a}={v_:.1f}" if isinstance(v_, float) else f"{a}={v_}"      # noqa: E731
    print("BENCH us " + " | ".join(f"B={B} " + " ".join(cell(a, v_) for a, v_ in row.items())
                                   for B, row in bench.items()), flush=True)
    print("  (commit = one layer; in the server it is one launch for all 69 layers, whose GPU time follows the "
          "layers' memory traffic, not 69 x this number)", flush=True)


for name, fn in (("state", sec_state), ("chain", sec_chain), ("align", sec_align), ("graph", sec_graph),
                 ("strided", sec_strided), ("bench", sec_bench)):
    if name not in SECTIONS:
        continue
    n0, t0 = len(FAIL), time.time()
    try:
        fn()
        bad = FAIL[n0:]
        print(f"SECTION {name}: {'PASS' if not bad else 'FAIL'} ({time.time() - t0:.0f} s"
              + (f"; {len(bad)} checks failed" if bad else "") + ")", flush=True)
    except Exception as ex:                                   # noqa: BLE001
        traceback.print_exc()
        FAIL.append(f"{name}: {type(ex).__name__}")
        print(f"SECTION {name}: FAIL (exception {type(ex).__name__}: {str(ex)[:300]})", flush=True)
        if not CPU:
            try:
                torch.cuda.synchronize()
            except Exception:                                 # noqa: BLE001
                pass

if os.environ.get("OUT"):
    with open(os.environ["OUT"], "w") as f:
        json.dump(RES, f, indent=1, default=str)
print("RECOVERSSM KERNELS: ALL PASS" if not FAIL else "RECOVERSSM KERNELS: FAILED: " + "; ".join(FAIL), flush=True)
sys.exit(1 if FAIL else 0)
