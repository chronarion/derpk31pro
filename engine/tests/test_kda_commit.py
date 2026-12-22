"""K31_COMMIT_CUDA's kernel (csrc/kdacommit.cu, docs/decode-kernels.md) on the GB300 at Kimi K3.1's shapes (69 KDA layers x 96
heads x 128 x 128 FP32 states) against vLLM's commit (the plan, the compaction and the fold in Triton). No model.
   engine/tests/run_unit.sh kdacommit test_kda_commit.py      (under 2 minutes; ~6 GB of HBM; KDA_Q=8: 8-row blocks)
  states  one request keeping 1 .. 5 tokens in place; three requests (3, 0 and 5); one that crosses a block boundary
          (kept tokens on both sides, all of them before it, one before it): every state against vLLM's, as a share of
          the state's largest value, and the convolution states bit for bit; no other slot touched
  bits    the same commit twice: the same bits; in a CUDA graph too
  times   us, median of 30, alone on the GPU: vLLM's compaction + fold, ours on 96 and 48 heads, on 152 / 76 blocks;
          and beside a stand-in drafter (K31_I8 GEMVs) as the engine's side stream runs it
  rows    (KDA_Q above 5; K31_KDA_ROWS, kdarows.py) records of KDA_Q rows, a step of 5 rows or fewer keeping 1 .. 5
          tokens: the 5-row variant against vLLM's commit and bit for bit the KDA_Q-row one's; their times
Output: PASS / FAIL lines, KDACOMMIT lines, "KDA COMMIT: ALL PASS" or "FAILED"."""
import os
import statistics
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ["K31_COMMIT_CUDA"] = "1"
import torch  # noqa: E402
from vllm.models.kimi_k3.nvidia.ops import recoverssm as R  # noqa: E402

from k31_engine import kdacommit  # noqa: E402

dev = torch.device("cuda")
L, H, K, SLOTS, REQS = int(os.environ.get("LAYERS", "69")), 96, 128, 5, 4
Q = int(os.environ.get("KDA_Q", "5"))       # rows of a verify block (8: the copy drafts' 8-row steps, the Q=8 kernel)
DIM = H * K
gen = torch.Generator(device=dev).manual_seed(77)
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def randn(*s):
    return torch.randn(*s, device=dev, generator=gen)


class Layer:
    gate_lower_bound, local_num_heads, head_dim = -5.0, H, K

    def __init__(self):
        n = 3 + Q - 1                                        # tokens a slot's convolution state holds
        self.kv_cache = [randn(SLOTS, n, 3 * DIM).to(torch.bfloat16), 0.1 * randn(SLOTS, H, K, K)]
        self.recoverssm_records = types.SimpleNamespace(correction=0.1 * randn(REQS, H, Q, K),
                                                        key_gate=randn(REQS, H, Q, 2 * K).to(torch.bfloat16))
        self.A_log, self.dt_bias = torch.rand(H, device=dev, generator=gen) * 2 - 1, randn(DIM)


layers = [Layer() for _ in range(L)]
stock_conv, stock_fold = R._compact_conv_state_kernel, R._commit_kda_state_kernel
ctx = R.KDARecoverSSMCommitContext.create(layers, spec_query_len=Q, max_num_reqs=REQS)
kdacommit.patch(R)
why = kdacommit.check(ctx)
check("the served layout is the kernel's", why is None, why or "")
base = [(ly.kv_cache[0].clone(), ly.kv_cache[1].clone()) for ly in layers]
MB = 16384


def restore():
    for ly, (c, s) in zip(layers, base):
        ly.kv_cache[0].copy_(c)
        ly.kv_cache[1].copy_(s)


def snapshot():
    return [(ly.kv_cache[0].clone(), ly.kv_cache[1].clone()) for ly in layers]


def commit(ours, keep, src, table=None, computed=None):
    """One commit: request b keeps keep[b] tokens, its state in slot src[b]."""
    n = len(keep)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32, device=dev)                        # noqa: E731
    acc, slots = i32(keep), i32(src)
    qsl = i32([Q * i for i in range(n + 1)])
    kw = {}
    if table is not None:
        kw = dict(block_table=i32(table), num_computed_tokens=i32(computed), mamba_block_size=MB)
    if not ours:
        kdacommit._S["ctx"] = None
        a, b = R._compact_conv_state_kernel, R._commit_kda_state_kernel
        R._compact_conv_state_kernel, R._commit_kda_state_kernel = stock_conv, stock_fold
        try:
            ctx.commit(acc, slots, qsl, **kw)
        finally:
            R._compact_conv_state_kernel, R._commit_kda_state_kernel = a, b
    else:
        ctx.commit(acc, slots, qsl, **kw)
    torch.cuda.synchronize()


CASES = {f"{n} kept, in place": dict(keep=[n], src=[1]) for n in range(1, Q + 1)}
CASES["three requests keeping 3, 0 and 5"] = dict(keep=[3, 0, 5], src=[1, 2, 4])
for name, n, before in (("3 of 5 before a block's end", 5, 3), ("the block's end after the last", 3, 3),
                        ("1 of 4 before a block's end", 4, 1)):
    CASES[name] = dict(keep=[n], src=[2], table=[[2, 3]], computed=[MB - before])
for name, kw in CASES.items():
    restore()
    commit(False, **kw)
    ref = snapshot()
    restore()
    commit(True, **kw)
    got = snapshot()
    worst, same_c, changed, touched = 0.0, True, 0, set()
    for (c0, s0), (c1, s1), (cb, sb) in zip(ref, got, base):
        same_c &= torch.equal(c0.view(torch.int16), c1.view(torch.int16))
        worst = max(worst, float((s0 - s1).abs().max() / s0.abs().max()))
        changed += int((s0 != sb).any(-1).any(-1).sum())
        for slot in range(SLOTS):
            if torch.equal(s0[slot], sb[slot]) != torch.equal(s1[slot], sb[slot]):
                touched.add(slot)
    exact = sum(int((a[1] == b[1]).sum()) for a, b in zip(ref, got)) / sum(a[1].numel() for a in ref)
    check(f"states, {name}", worst < 1e-6 and same_c and changed > 0 and not touched,
          f"(largest difference {worst:.1e} of the largest value, {100 * exact:.2f}% bit-equal, {changed} heads "
          f"changed; convolution states {'bit-equal' if same_c else 'DIFFER'}; slots {sorted(touched) or 'as stock'})")
# bits, twice
kw = dict(keep=[3], src=[1])
restore()
commit(True, **kw)
one = snapshot()
restore()
commit(True, **kw)
two = snapshot()
eq = lambda a, b: all(torch.equal(x[0].view(torch.int16), y[0].view(torch.int16)) and               # noqa: E731
                      torch.equal(x[1].view(torch.int32), y[1].view(torch.int32)) for x, y in zip(a, b))
check("the same commit twice: the same bits", eq(one, two))
# times
st = kdacommit._static(ctx)
slots1 = torch.tensor([1], dtype=torch.int32, device=dev)
ctx.commit_lens[0], ctx.final_state_indices[0] = 3, 1
ctx.boundary_state_indices[0], ctx.boundary_recovery_lens[0] = 0, 0


def us(fn, reps=30):
    ts = []
    fn()
    torch.cuda.synchronize()
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(2_000_000)                         # (~1 ms: the launches queue up behind it)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    return statistics.median(ts[3:])


def ours(blocks):
    st.blocks = blocks
    kdacommit.launch(st, slots1, 1, 0, H)


keep3, qsl5 = torch.tensor([3], dtype=torch.int32, device=dev), torch.tensor([0, 5], dtype=torch.int32, device=dev)


def stock():
    R._compact_conv_state_kernel, R._commit_kda_state_kernel = stock_conv, stock_fold
    ctx.commit(keep3, slots1, qsl5)


print(f"KDACOMMIT times, us: vLLM's commit (plan + compaction + fold) {us(stock):.1f}; ours " + ", ".join(
    f"{b} blocks {us(lambda: ours(b)):.1f}" for b in (152, 114, 76)), flush=True)
if Q > 5:                                    # K31_KDA_ROWS: a step of 5 rows or fewer folds with the 5-row variant
    from k31_engine import kdarows

    def ours_rows(rows):
        st.blocks = 152
        kdacommit.launch(st, slots1, 1, 0, H, rows)
    print(f"KDACOMMIT rows: records of {Q} rows, a request keeping 3 tokens, 152 blocks, us: " + "; ".join(
        [f"the 5-row variant {us(lambda: ours_rows(5)):.1f}, the {Q}-row {us(lambda: ours_rows(None)):.1f}"]), flush=True)
try:
    from k31_engine import w8i
    shapes = [(8192, 7168), (7168, 6144), (28672, 7168), (7168, 14336)] * 5
    ws = {s: w8i.I8W(randn(*s).mul_(0.02).to(torch.bfloat16)) for s in set(shapes)}
    xs = {k: randn(4, k).to(torch.bfloat16) for k in {s[1] for s in shapes}}
    ys = {s: torch.empty(4, s[0], dtype=torch.bfloat16, device=dev) for s in shapes}

    def gemvs():
        for s in shapes:
            ws[s](xs[s[1]], out=ys[s])
    gemvs()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gemvs()
    side = torch.cuda.Stream()

    def beside(fn):
        def run():
            main = torch.cuda.current_stream()
            side.wait_stream(main)
            with torch.cuda.stream(side):
                fn()
            g.replay()
            main.wait_stream(side)
        return run
    print(f"KDACOMMIT beside the drafter's 20 GEMVs, us: GEMVs alone {us(g.replay):.1f}; + vLLM's commit on a side stream "
          f"{us(beside(stock)):.1f}; + ours {us(beside(lambda: ours(152))):.1f}", flush=True)
except Exception as ex:                                     # noqa: BLE001
    print(f"KDACOMMIT beside the GEMVs: not measured ({type(ex).__name__}: {ex})", flush=True)
if Q > 5:                                    # K31_KDA_ROWS: the 5-row variant's folds against vLLM's and the Q-row one's
    for n in range(1, 6):
        kw = dict(keep=[n], src=[1])
        restore()
        commit(False, **kw)
        ref = snapshot()
        restore()
        commit(True, **kw)                   # (no bound: the Q-row variant)
        full = snapshot()
        restore()
        kdarows._S["commit"] = 5
        try:
            commit(True, **kw)
        finally:
            kdarows._S["commit"] = None
        got = snapshot()
        worst = max(float((s0 - s1).abs().max() / s0.abs().max()) for (_, s0), (_, s1) in zip(ref, got))
        same_c = all(torch.equal(c0.view(torch.int16), c1.view(torch.int16)) for (c0, _), (c1, _) in zip(ref, got))
        bits = all(torch.equal(x[0].view(torch.int16), y[0].view(torch.int16)) and torch.equal(x[1].view(torch.int32),
                                                                                            y[1].view(torch.int32))
                   for x, y in zip(full, got))
        check(f"rows: {n} kept in records of {Q}, the 5-row variant", worst < 1e-6 and same_c and bits,
              f"(against vLLM's: largest difference {worst:.1e}, convolution states {'bit-equal' if same_c else 'DIFFER'}; "
              f"against the {Q}-row variant: {'bit for bit' if bits else 'APART'})")
        del ref, full, got
    restore()
print("KDA COMMIT: " + ("ALL PASS" if not fails else f"FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
