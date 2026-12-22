"""K31_COMMIT_CUDA's wiring (k31_engine/kdacommit.py) without a GPU: vLLM's own commit of the image (its plan, compaction
and fold kernels in Triton's CPU interpreter) against the same call with the patch on, whose one launch is computed here in
plain torch from nothing but the argument structure the library would get (the states', records' and convolution states'
addresses and strides, the plan's arrays, the gate parameters). Every state and convolution state is compared: one request
keeping 1 .. 5 tokens, three requests (one keeps none), a request that crosses a block boundary, padded pages, 4 layers in
two contexts. Also: the runtime flag, a layout or a backend the kernel does not serve, and the variant by the step's rows.
The kernel itself: tests/test_kda_commit.py (GPU).
   python3 tests/test_kda_commit_cpu.py      (in the image; "KDA COMMIT CPU: ALL PASS")"""
import ctypes
import os
import sys
import types

os.environ["TRITON_INTERPRET"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["K31_COMMIT_CUDA"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
from vllm.models.kimi_k3.nvidia.ops import recoverssm as R  # noqa: E402

from k31_engine import flags, kdacommit, kdarows  # noqa: E402

torch.set_num_threads(4)
torch.manual_seed(12)
L, H, K, SLOTS, REQS, Q, MB = 4, 2, 128, 5, 4, 5, 16384
fails = []
logged = []
kdacommit._LOG = logged.append


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def at(addr, n, dtype):
    """n elements of dtype at an address, as a tensor over that memory."""
    size = {torch.float32: 4, torch.bfloat16: 2, torch.int32: 4, torch.int64: 8}[dtype] * n
    return torch.frombuffer((ctypes.c_char * size).from_address(addr), dtype=dtype)


class Lib:
    """csrc/kdacommit.cu's arithmetic from its arguments alone."""

    def __init__(self):
        self.calls = []

    def kdacommit_launch(self, stream, args, blocks, q):
        a = ctypes.cast(args, ctypes.POINTER(kdacommit._Args)).contents
        self.calls.append((a.layers, a.heads, a.h0, a.nh, a.reqs, blocks, q))
        i64 = {n: at(getattr(a, n), a.layers, torch.int64).tolist() for n in ("state", "state_slot", "corr", "corr_row", "kg", "kg_row",
                                                                            "conv", "conv_slot", "conv_ch", "conv_tok")}
        plan = {n: at(getattr(a, n), a.reqs, torch.int32).tolist() for n in ("lens", "finals", "bounds", "blens")}
        slots = at(a.slots, (a.reqs - 1) * a.slot_stride + 1, torch.int32)[::a.slot_stride].tolist()
        a_log, bias = at(a.a_log, a.layers * a.heads, torch.float32), at(a.dt_bias, a.layers * a.heads * K, torch.float32)
        for b in range(a.reqs):
            n, fin, bnd, bl = min(plan["lens"][b], q), plan["finals"][b], plan["bounds"][b], plan["blens"][b]
            if slots[b] <= 0 or n <= 0 or fin <= 0:
                continue
            for ly in range(a.layers):
                conv, cs, ch, ct = (i64[k][ly] for k in ("conv", "conv_slot", "conv_ch", "conv_tok"))
                tokens = [torch.stack([at(conv + 2 * (slots[b] * cs + c * ch + t * ct), 1, torch.bfloat16)[0]
                                       for c in range(3 * a.heads * K)]) for t in range(n + 2)]
                for h in range(a.h0, a.h0 + a.nh):
                    st = lambda s: at(i64["state"][ly] + 4 * (s * i64["state_slot"][ly] + h * K * K), K * K, torch.float32).view(K, K)  # noqa: E731,B023
                    u = at(i64["corr"][ly] + 4 * (b * i64["corr_row"][ly] + h * a.q * K), n * K, torch.float32).view(n, K)
                    kg = at(i64["kg"][ly] + 2 * (b * i64["kg_row"][ly] + h * a.q * 2 * K), n * 2 * K, torch.bfloat16).view(n, 2 * K).float()
                    k = kg[:, :K] * ((kg[:, :K] ** 2).sum(1, keepdim=True) + 1e-6).rsqrt()
                    d = torch.exp(a.lower * torch.sigmoid(torch.exp(a_log[ly * a.heads + h]) * (kg[:, K:] + bias[(ly * a.heads + h) * K:][:K])))
                    S = st(slots[b]).clone()
                    for t in range(n):
                        S = S * d[t] + u[t][:, None] * k[t][None, :]
                        if bnd > 0 and t + 1 == bl:
                            st(bnd).copy_(S)
                    st(fin).copy_(S)
                for c in range(3 * a.heads * K):
                    for s in range(3):
                        if bnd > 0:
                            at(conv + 2 * (bnd * cs + c * ch + s * ct), 1, torch.bfloat16)[0] = tokens[bl - 1 + s][c]
                        at(conv + 2 * (fin * cs + c * ch + s * ct), 1, torch.bfloat16)[0] = tokens[n - 1 + s][c]
        return 0


class Layer:
    gate_lower_bound, local_num_heads, head_dim = -5.0, H, K

    def __init__(self, pad=32, dtype=torch.float32):
        n = 3 + Q - 1                                        # tokens a slot's convolution state holds; padded pages
        cst, sst = n * 3 * H * K + pad, H * K * K + pad
        self.kv_cache = [torch.as_strided(torch.randn(SLOTS * cst).to(torch.bfloat16), (SLOTS, n, 3 * H * K), (cst, 3 * H * K, 1)),
                         torch.as_strided((0.1 * torch.randn(SLOTS * sst)).to(dtype), (SLOTS, H, K, K), (sst, K * K, K, 1))]
        self.recoverssm_records = types.SimpleNamespace(correction=0.1 * torch.randn(REQS, H, Q, K),
                                                        key_gate=torch.randn(REQS, H, Q, 2 * K).to(torch.bfloat16))
        self.A_log, self.dt_bias = torch.rand(H) * 2 - 1, torch.randn(H * K)


layers = [Layer() for _ in range(L)]
make = lambda ls: R.KDARecoverSSMCommitContext.create(ls, spec_query_len=Q, max_num_reqs=REQS)              # noqa: E731
ctxs = [make(layers[:3]), make(layers[3:])]                  # (two groups, as with the drafter's keys in CPU memory)
stock = R._compact_conv_state_kernel, R._commit_kda_state_kernel
kdacommit._S["lib"] = lib = Lib()
torch.cuda.current_stream = lambda *a, **k: types.SimpleNamespace(cuda_stream=0)
kdacommit.BLOCKS = 152
kdacommit.patch(R)
ours = R._compact_conv_state_kernel, R._commit_kda_state_kernel
kdacommit.patch(R)
check("the patch stands in for both kernels, once", ours[0] is R._compact_conv_state_kernel and ours[0] is not stock[0]
      and ours[1] is not stock[1])
base = [tuple(t.clone() for t in ly.kv_cache) for ly in layers]


def commit(patched, keep, src, table=None, computed=None):
    for ly, b in zip(layers, base):
        for t, v in zip(ly.kv_cache, b):
            t.copy_(v)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)                                    # noqa: E731
    kw = {} if table is None else dict(block_table=i32(table), num_computed_tokens=i32(computed), mamba_block_size=MB)
    R._compact_conv_state_kernel, R._commit_kda_state_kernel = ours if patched else stock
    for c in ctxs:
        c.commit(i32(keep), i32(src), i32([Q * i for i in range(len(keep) + 1)]), **kw)
    return [tuple(t.clone() for t in ly.kv_cache) for ly in layers]


CASES = {f"{n} kept, in place": dict(keep=[n], src=[1]) for n in (1, 3, 5)}
CASES["three requests keeping 3, 0 and 5"] = dict(keep=[3, 0, 5], src=[1, 2, 4])
CASES["3 of 5 before a block's end"] = dict(keep=[5], src=[2], table=[[2, 3]], computed=[MB - 3])
CASES["the block's end after the last"] = dict(keep=[3], src=[2], table=[[2, 3]], computed=[MB - 3])
for name, kw in CASES.items():
    ref = commit(False, **kw)
    lib.calls.clear()
    got = commit(True, **kw)
    worst = max(float((a[1] - b[1]).abs().max() / a[1].abs().max()) for a, b in zip(ref, got))
    same = all(torch.equal(a[0].contiguous().view(torch.int16), b[0].contiguous().view(torch.int16)) for a, b in zip(ref, got))
    moved = sum(int((a[1] != b[1]).any(-1).any(-1).sum()) for a, b in zip(ref, base))
    check(f"{name}: vLLM's states", worst < 2e-6 and same and moved > 0 and len(lib.calls) == 2,
          f"(apart by {worst:.1e} of the largest value, {moved} heads moved; convolution states {'bit-equal' if same else 'DIFFER'})")
check("a launch a context, over all its layers and heads, one block a processor, 5-row variant",
      lib.calls == [(3, H, 0, H, 1, 152, 5), (1, H, 0, H, 1, 152, 5)], str(lib.calls))
check("the log says so once", len([m for m in logged if "as one kernel" in m]) == 1, str(logged))
# the step's rows (kdarows) pick the variant; the records' room stays the stride
kdarows._S["commit"] = 5
q8 = kdarows.q_for(8, kdarows.commit_rows())
kdarows._S["commit"] = None
check("the variant of a 5-row step in records of 8", q8 == 5 and kdarows.q_for(8, None) == 8)
# the runtime flag
flags._over["K31_COMMIT_CUDA"] = "0"
lib.calls.clear()
ref, got = commit(False, [3], [1]), commit(True, [3], [1])
eq = lambda a, b: all(torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)) for p, q in zip(a, b)     # noqa: E731
                      for x, y in zip(p, q))
check("K31_COMMIT_CUDA=0 in the control file: vLLM's kernels, bit for bit", not lib.calls and eq(ref, got))
flags._over.clear()
# what the kernel does not serve
half = [Layer(dtype=torch.bfloat16)]
check("BF16 states: refused", "states" in (kdacommit.check(make(half)) or ""))
odd = make(layers[:1])
object.__setattr__(odd, "backend", "cute")
check("vLLM's CuTe commit: refused (its fold does not pass here, so the compaction must not be held)",
      "CuTe" in (kdacommit.check(odd) or ""))
print("KDA COMMIT CPU: " + ("ALL PASS" if not fails else "FAILED: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
