"""CPU check of K31_KDA_CORE's kernel (csrc/kdacore.cu) before it meets a GPU: the same source compiled for the host
(-DKDACORE_EMU, kdacore_emu.h: one block as 256 fibers, the tensor-core operations written out from their fragment
layouts) against plain-torch references of the four kernels it replaces (recoverssm_standins.py for the convolution
and the verify). Indices, layouts, the chunked form of the verify, short and null requests, head ranges; not the GPU's
instructions (tests/test_kda_core.py). K31_KDA_ROWS (kdarows.py): the 5-row variant in records of 8 rows (a step of 4
drafts at DRAFTS=7) against the references, and bit for bit what it computes in records of 5 (DRAFTS=4).
  nice -n 19 python3 -I tests/test_kda_core_cpu.py     (in the image; cores 60-63; about a minute)"""
import os
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)
sys.path[:0] = [HERE, ENGINE]
import torch  # noqa: E402

SRC = os.path.join(ENGINE, "k31_engine", "csrc", "kdacore.cu")
so = os.path.join(tempfile.mkdtemp(), "libkdacore_emu.so")
subprocess.run(["g++", "-O1", "-std=c++20", "-ffp-contract=off", "-fno-strict-aliasing", "-DKDACORE_EMU", "-w", "-shared",
                "-fPIC", "-x", "c++", "-I", "/usr/local/cuda/include", SRC, "-o", so], check=True)
os.environ["K31_KDA_CORE_LIB"] = so
import ctypes  # noqa: E402

import recoverssm_standins as st  # noqa: E402
from k31_engine import kdacore  # noqa: E402

kdacore.LIB = so
torch.manual_seed(5)
torch.set_num_threads(2)
K = 128
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def e4m3(w, g=128):
    """w8a16.quantize's codes (uint8) and BF16 row scales for [N, 128]."""
    s = (w.abs().amax(-1) / 448.0).clamp_min(1e-30).to(torch.bfloat16)
    q = (w / s.float()[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.contiguous(), s.contiguous()


class Layer:
    def __init__(self, H, Q, slots=4, reqs=3, pad=64):
        dim = H * K
        self.H, self.Q, self.dim = H, Q, dim
        L = 3 + Q - 1
        cst = L * 3 * dim + pad                             # (a padded page: the slot stride is not the content's)
        self.conv = torch.as_strided(torch.randn(slots * cst).to(torch.bfloat16), (slots, L, 3 * dim), (cst, 3 * dim, 1))
        sst = H * K * K + pad
        self.state = torch.as_strided(0.1 * torch.randn(slots * sst), (slots, H, K, K), (sst, K * K, K, 1))
        self.conv_w = 0.5 * torch.randn(3 * dim, 4)
        self.A_log = torch.empty(H).uniform_(-1, 1)
        self.dt_bias = torch.randn(dim)
        self.fb_w = 0.1 * torch.randn(dim, K)
        self.fb, self.fb_s = e4m3(self.fb_w)
        self.nw = (1 + 0.1 * torch.randn(K)).to(torch.bfloat16)
        self.rec = st.KDARecoverSSMRecords.allocate(reqs, H, Q, K, torch.bfloat16, "cpu")
        self.lower, self.eps = -5.0, 1e-5

    def copy(self):
        o = object.__new__(Layer)
        o.__dict__.update(self.__dict__)
        o.conv = self.conv.contiguous().clone()
        o.state = self.state
        o.rec = types.SimpleNamespace(correction=self.rec.correction.clone(), key_gate=self.rec.key_gate.clone())
        return o

    def ops(self):
        return dict(conv_state=self.conv, state=self.state, conv_weight=self.conv_w, A_log=self.A_log,
                    dt_bias=self.dt_bias, fb=self.fb, fb_s=self.fb_s, norm_weight=self.nw, records=self.rec,
                    lower=self.lower, eps=self.eps, heads=self.H)


def reference(lay, p, qsl, slots, T):
    """vLLM's four kernels, in torch: out [T, dim]."""
    H, dim, Q = lay.H, lay.dim, lay.Q
    q_ = lay.fb.float()
    fa = p[:, 4 * dim:4 * dim + K].float()
    g1 = ((fa @ q_.t()) * lay.fb_s.float()).to(torch.bfloat16)
    n = len(slots)
    mq = st.causal_conv1d_update(p[:, :3 * dim], lay.conv.transpose(-1, -2), lay.conv_w, None, "silu",
                                 conv_state_indices=slots, num_accepted_tokens=torch.ones(n, dtype=torch.int32),
                                 query_start_loc=qsl, max_query_len=Q, out=torch.zeros(T, 3 * dim, dtype=torch.bfloat16))
    q, k, v = (x.reshape(1, T, H, K) for x in mq.split(dim, dim=-1))
    o = st.kda_recoverssm_verify(q, k, v, g1.view(1, T, H, K), p[:, 4 * dim + K:4 * dim + K + H].unsqueeze(0),
                                 lay.A_log, lay.dt_bias, lay.lower, lay.state, lay.rec, qsl, slots, Q,
                                 torch.zeros(1, T, H, K, dtype=torch.bfloat16))
    of = o[0].float()
    g2 = p[:, 3 * dim:4 * dim].view(T, H, K).float()
    y = of * (1.0 / (of.pow(2).mean(-1, keepdim=True) + lay.eps).sqrt()) * lay.nw.float() * torch.sigmoid(g2)
    return y.to(torch.bfloat16).reshape(T, dim)


def ulp16(a, b):
    """BF16 steps between two tensors (0: bit-equal; the sign-magnitude codes as ordered integers)."""
    def o(x):
        i = x.contiguous().view(torch.int16).int()
        return torch.where(i < 0, -(i & 0x7FFF), i)
    return (o(a) - o(b)).abs()


def run(name, H, Q, rows, slot_ids, T=None, h0=0, nh=None, q=None):
    """q: the variant's rows (kdarows.q_for); None: the room Q, as Core.launch without a bound."""
    nh = H - h0 if nh is None else nh
    lay = Layer(H, Q)
    dim, n = lay.dim, len(rows)
    qsl = torch.tensor([0] + list(torch.tensor(rows).cumsum(0)), dtype=torch.int32)
    slots = torch.tensor(slot_ids, dtype=torch.int32)
    used = int(qsl[-1])
    T = used if T is None else T
    N = 4 * dim + K + H
    p = torch.empty(T, (N + 127) // 128 * 128, dtype=torch.bfloat16)
    p.copy_(torch.randn_like(p.float()))
    ref_lay, our_lay = lay, None
    import copy as _c
    our_lay = _c.copy(lay)
    our_lay.conv = torch.as_strided(lay.conv._base.clone() if lay.conv._base is not None else lay.conv.clone(),
                                    lay.conv.shape, lay.conv.stride())
    our_lay.rec = types.SimpleNamespace(correction=lay.rec.correction.clone(), key_gate=lay.rec.key_gate.clone())
    conv0 = our_lay.conv.clone()
    ref = reference(ref_lay, p, qsl, slots, T)
    why = kdacore.Core.check(**our_lay.ops())
    check(f"{name}: operands accepted", why is None, str(why or ""))
    core = kdacore.Core(**our_lay.ops())
    out = torch.full((T, nh * K), 7.0, dtype=torch.bfloat16)
    a = core.a
    dd = lay.dim
    a.cq, a.ck, a.cv, a.cg = h0 * K, dd + h0 * K, 2 * dd + h0 * K, 3 * dd + h0 * K
    a.cfa, a.cbeta = 4 * dd, 4 * dd + K + h0
    a.p, a.ld, a.out, a.out_ld = p.data_ptr(), p.stride(0) if T > 1 else p.shape[1], out.data_ptr(), nh * K
    a.qsl, a.slots, a.slot_stride, a.h0 = qsl.data_ptr(), slots.data_ptr(), 1, h0
    a.out_g = 8 * K
    rc = kdacore.lib().kdacore_launch(None, ctypes.byref(a), nh, n, core.q if q is None else q, 0)
    check(f"{name}: runs", rc == 0, f"(rc {rc})")
    if rc:
        return
    live = torch.zeros(T, dtype=torch.bool)
    for b in range(n):
        live[int(qsl[b]):int(qsl[b + 1])] = True
    ro = ref[:, h0 * K:(h0 + nh) * K]
    d = ulp16(out[live], ro[live])
    rel = (out[live].float() - ro[live].float()).abs().max() / ro[live].float().abs().max().clamp_min(1e-9)
    check(f"{name}: outputs", float((d == 0).float().mean()) > 0.98 and float(rel) < 2e-2,
          f"{100 * float((d == 0).float().mean()):.2f}% bit-equal, max {int(d.max())} BF16 steps, rel {float(rel):.1e}")
    if T > used:
        check(f"{name}: rows past the requests untouched", bool((out[~live] == 7.0).all()))
    ch = torch.cat([torch.arange(s * dim + h0 * K, s * dim + (h0 + nh) * K) for s in range(3)])
    ok = torch.equal(our_lay.conv[:, :, ch], ref_lay.conv[:, :, ch])
    rest = torch.ones(3 * dim, dtype=torch.bool)
    rest[ch] = False
    ok2 = torch.equal(our_lay.conv[:, :, rest], conv0[:, :, rest])
    check(f"{name}: the rolled convolution state", ok and ok2, "bit-equal; other heads' channels untouched" if ok and ok2
          else f"own {ok} others {ok2}")
    for b in range(n):
        if slot_ids[b] <= 0:
            continue
        r = rows[b]
        kg, kgr = our_lay.rec.key_gate[b, h0:h0 + nh, :r], ref_lay.rec.key_gate[b, h0:h0 + nh, :r]
        u, ur = our_lay.rec.correction[b, h0:h0 + nh, :r], ref_lay.rec.correction[b, h0:h0 + nh, :r]
        same = float((ulp16(kg, kgr) == 0).float().mean())
        er = float((u - ur).abs().max() / ur.abs().max())
        check(f"{name}: request {b}'s records", same > 0.999 and er < 1e-4,
              f"keys and gates {100 * same:.2f}% bit-equal, corrections max rel {er:.1e}")


run("5 rows", 2, 5, [5], [1])
run("3 of 5 rows", 2, 5, [3], [2], T=5)
run("1 row", 2, 5, [1], [1])
run("two requests (5, 2 rows)", 2, 5, [5, 2], [3, 1])
run("a null request", 2, 5, [2, 3], [0, 1])
run("heads 2-3 of 4", 4, 5, [5], [1], h0=2, nh=2)
run("7 rows (6 drafts)", 2, 7, [7], [1])
run("8 rows", 2, 8, [8], [1])
# K31_KDA_ROWS: records of 8 rows (DRAFTS=7), a step of 5 rows or fewer on the 5-row variant
run("5 rows in records of 8, the 5-row variant", 2, 8, [5], [1], q=5)
run("3 of 8 rows in records of 8, the 5-row variant", 2, 8, [3], [2], T=5, q=5)
run("two requests (5, 2 rows) in records of 8, the 5-row variant", 2, 8, [5, 2], [3, 1], q=5)


def rooms_alike():
    """The 5-row variant on the same rows in records of 5 and of 8: the same bits (the records' room is only their stride,
    and the convolution state's length)."""
    torch.manual_seed(31)
    H, dim = 4, 4 * K
    five = Layer(H, 5)
    eight = Layer(H, 8)
    for k_ in ("conv_w", "A_log", "dt_bias", "fb_w", "fb", "fb_s", "nw"):
        setattr(eight, k_, getattr(five, k_))
    eight.state = five.state
    eight.conv[:, :7] = five.conv
    rows, slot_ids = [5, 3], [1, 2]
    qsl = torch.tensor([0, 5, 8], dtype=torch.int32)
    slots = torch.tensor(slot_ids, dtype=torch.int32)
    p = torch.randn(8, (4 * dim + K + H + 127) // 128 * 128).to(torch.bfloat16)
    outs = []
    for lay in (five, eight):
        st0 = lay.state.clone()
        core = kdacore.Core(**lay.ops())
        out = torch.full((8, dim), 7.0, dtype=torch.bfloat16)
        a = core.a
        a.cq, a.ck, a.cv, a.cg, a.cfa, a.cbeta = 0, dim, 2 * dim, 3 * dim, 4 * dim, 4 * dim + K
        a.p, a.ld, a.out, a.out_ld, a.out_g = p.data_ptr(), p.stride(0), out.data_ptr(), dim, 8 * K
        a.qsl, a.slots, a.slot_stride, a.h0 = qsl.data_ptr(), slots.data_ptr(), 1, 0
        rc = kdacore.lib().kdacore_launch(None, ctypes.byref(a), H, 2, 5, 0)
        outs.append((rc, out, lay.conv[:, :7].clone(), lay.rec.correction[:, :, :5].clone(),
                     lay.rec.key_gate[:, :, :5].clone(), torch.equal(lay.state, st0)))
    (r5, o5, c5, u5, k5, s5), (r8, o8, c8, u8, k8, s8) = outs
    eq = lambda x, y: torch.equal(x.view(torch.int16) if x.dtype == torch.bfloat16 else x.view(torch.int32),   # noqa: E731
                                  y.view(torch.int16) if y.dtype == torch.bfloat16 else y.view(torch.int32))
    rec = all(eq(u5[b, :, :r], u8[b, :, :r]) and eq(k5[b, :, :r], k8[b, :, :r]) for b, r in enumerate(rows))
    check("the 5-row variant in records of 8 and of 5: the same bits (outputs, convolution states, records)",
          r5 == 0 and r8 == 0 and eq(o5, o8) and eq(c5, c8) and rec and s5 and s8,
          f"(rc {r5}/{r8}; outputs {eq(o5, o8)}, convolution states {eq(c5, c8)}, records {rec})")


rooms_alike()
print("KDA CORE CPU: " + ("ALL PASS" if not fails else "FAILED: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
