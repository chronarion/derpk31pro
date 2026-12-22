"""K31_DRAFT_CAND on one GPU (docs/decode-kernels.md): csrc/draftcand.cu against vLLM's own sampler and K31_DRAFT_TOPP's
masks, given the same rows masked to the candidates.
  1. the candidates are every slice's 16 largest logits, each at its place, but for the last of them (bins of 8 BF16
     values, 1/16 octave, below the slice's largest; in a bin the lower tokens);
  2. per position, with the token before taken from the kernels' own drafts: the verifier's rows (the logits kept, -inf
     elsewhere) and the drafted tokens, over greedy and sampled requests, top-p, top-k and padding rows, 1 - 8
     conversations;
  3. a captured CUDA graph replayed on other inputs gives what the eager launches give, and a launch repeated gives the
     same bits;
  4. the time of the stage, against vLLM's loop in a graph of its own.
  python3 tests/test_draftcand.py               ("DRAFT CAND: ALL PASS"; under 2 min)"""
import os
import sys

os.environ["K31_DRAFT_TOPP"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample  # noqa: E402

from k31_engine import draftcand as C  # noqa: E402
from k31_engine import drafttopp as P  # noqa: E402

dev = torch.device("cuda:0")
torch.manual_seed(0)
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


n, SLOTS = 4, 8
st = C.State(dev)
V, S = st.V, st.S
assert st.n == n
w1 = (torch.randn(V, 512, device=dev) * 0.15).to(torch.bfloat16)
w2 = (torch.randn(V, 512, device=dev) * 0.15).to(torch.bfloat16)
ids = torch.zeros(64, dtype=torch.int32, device=dev)
anchor = torch.arange(SLOTS, dtype=torch.int64, device=dev) * n
tok = torch.zeros((SLOTS, n), dtype=torch.int64, device=dev)
idx = torch.full((SLOTS * n,), -1, dtype=torch.int64, device=dev)
pos = torch.zeros(SLOTS * n, dtype=torch.int64, device=dev)
temp = torch.zeros(SLOTS, dtype=torch.float32, device=dev)
seeds = torch.zeros(SLOTS, dtype=torch.int64, device=dev)
topp = torch.ones(SLOTS, dtype=torch.float32, device=dev)
topk = torch.full((SLOTS,), 1 << 30, dtype=torch.int32, device=dev)
values = torch.zeros((SLOTS, n, V), dtype=torch.bfloat16, device=dev)
base = torch.zeros((SLOTS * n, V), dtype=torch.bfloat16, device=dev)
cols = torch.arange(n, dtype=torch.int32, device=dev)
g = torch.Generator(device=dev).manual_seed(3)


def inputs(R, sharp=3.0, pad=False):
    """New inputs for R requests (in slots of their own order), the last one a padding row with `pad`."""
    base[:R * n] = (torch.randn((R * n, V), device=dev, generator=g) * sharp).to(torch.bfloat16)
    base[:R * n, torch.randint(0, V, (12,), device=dev, generator=g)] += 9.0
    ids.copy_(torch.randint(0, V, (64,), device=dev, generator=g).int())
    slots = torch.randperm(SLOTS, device=dev, generator=g)[:R]
    idx[:R * n] = slots.repeat_interleave(n)
    if pad:
        idx[(R - 1) * n:R * n] = -1
    pos[:R * n] = torch.randint(1000, 100000, (R,), device=dev, generator=g).repeat_interleave(n) + \
        torch.arange(n, device=dev).repeat(R)
    seeds.copy_(torch.randint(-(1 << 62), 1 << 62, (SLOTS,), device=dev, generator=g))
    values.fill_(7.0)


def settings(kind):
    t = {"greedy": 0.0, "T 0.6": 0.6, "T 1": 1.0, "T 1 top-p 0.95": 1.0, "T 0.7 top-p 0.8": 0.7, "T 1 top-k 40": 1.0,
         "T 0.8 top-k 200 top-p 0.9": 0.8}[kind]
    temp.fill_(t)
    topp.fill_(0.95 if "0.95" in kind else 0.8 if "p 0.8" in kind else 0.9 if "0.9" in kind else 1.0)
    topk.fill_(40 if "k 40" in kind else 200 if "200" in kind else 1 << 30)


def ours(R):
    C.select(st, base[:R * n], idx, values)
    C.draft(st, R, w1, w2, ids, anchor, tok, idx, pos, temp, seeds, topp, topk, values)


def cands(rows):
    """(places [rows, S, KC] in their slices, logits) of the last selection."""
    return torch.cat([st.ci[0, :rows], st.ci[1, :rows]], 1).to(torch.int64), \
        torch.cat([st.cv[0, :rows], st.cv[1, :rows]], 1)


def mask_of(R):
    m = torch.zeros((R * n, V), dtype=torch.bool, device=dev)
    at = cands(R * n)[0] + torch.arange(S, device=dev)[None, :, None] * C.SL
    m.scatter_(1, at.view(R * n, -1), True)
    return m


# ---- 1. the candidates
ok = True
for sharp in (3.0, 0.2, 40.0):
    inputs(2, sharp)
    if sharp == 0.2:
        base[:4] = (base[:4].float() * 4).round().div(4).to(torch.bfloat16)      # (many equal values)
    C.select(st, base[:8], idx, values)
    torch.cuda.synchronize()
    b = base[:8].view(8, S, C.SL)
    ci, cv = cands(8)
    bits = b.view(torch.int16).to(torch.int64) & 0xFFFF
    key = torch.where(bits >= 0x8000, 0x7FFF - (bits & 0x7FFF), 0x8000 + bits)     # in the logits' order
    d = ((key.max(2, keepdim=True).values - key) >> 3).clamp(max=63)
    order = d * C.SL + torch.arange(C.SL, device=dev)                              # (bin, then token)
    want = order.topk(C.KC, dim=2, largest=False).indices.sort(dim=2).values
    ok &= torch.equal(want, ci.sort(dim=2).values) and torch.equal(torch.gather(b, 2, ci), cv)
check("the candidates are each slice's 16 largest (the last to 1/16 octave)", ok)

# ---- 2. rows and tokens against vLLM's sampler
tot = {}
scratch = P.Scratch(SLOTS * n, V, dev)
for kind in ("greedy", "T 0.6", "T 1", "T 1 top-p 0.95", "T 0.7 top-p 0.8", "T 1 top-k 40", "T 0.8 top-k 200 top-p 0.9"):
    d = tot[kind] = {"draws": 0, "tokens": 0, "kept": 0, "extra": 0, "same": 0, "near": 0, "rows": 0, "other": 0}
    for rnd in range(24):
        R = (1, 2, 8)[rnd % 3]
        inputs(R, (3.0, 1.0)[rnd % 2], pad=rnd % 4 == 3 and R > 1)
        settings(kind)
        ours(R)
        torch.cuda.synchronize()
        m = mask_of(R).view(R, n, V)
        vref = torch.full_like(values, 7.0)
        vref_used = idx[:R * n:n]
        for i in range(n):
            prev = ids[anchor[:R]].long() if i == 0 else tok[:R, i - 1]
            bias = (w1[prev].float() @ w2.float().T).to(torch.bfloat16)
            lg = torch.where(m[:, i], base[:R * n].view(R, n, V)[:, i] + bias, float("-inf")).contiguous()
            ix = idx[:R * n].view(R, n)[:, i].contiguous()
            P.apply(lg, ix, temp, topp, topk, scratch, False)
            t = gumbel_sample(lg, ix, temp, seeds, pos[:R * n].view(R, n)[:, i].contiguous() - 1, apply_temperature=True,
                              is_drafting=True, logits_cache=vref, logits_cache_col=cols[i])
            live = ix >= 0
            d["draws"] += int(live.sum())
            d["tokens"] += int((t == tok[:R, i])[live].sum())
            for r in range(R):
                if int(ix[r]) < 0:
                    continue
                a, b = values[int(ix[r]), i], vref[int(ix[r]), i]
                fa, fb = a > float("-inf"), b > float("-inf")
                d["rows"] += 1
                d["kept"] += int((fa & fb).sum())
                d["extra"] += int((fa != fb).sum())
                x, y = a[fa & fb], b[fa & fb]
                same = x.view(torch.int16) == y.view(torch.int16)
                d["same"] += int(same.sum())
                d["near"] += int(((x.view(torch.int16).int() - y.view(torch.int16).int()).abs() <= 1).sum())
        untouched = [s for s in range(SLOTS) if s not in vref_used.tolist()]
        d["other"] += int((values[untouched] != 7.0).sum()) if untouched else 0
    share = 1 - d["same"] / max(d["kept"], 1)
    check(f"{kind}: the drafted tokens are vLLM's", d["tokens"] >= 0.99 * d["draws"], f"({d['tokens']} of {d['draws']})")
    # (the bias's FP32 sum runs in another order than torch's matmul: a last bit here and there. The top-p / top-k cut is an
    # estimate by bins, which drafttopp.py corrects by each 8,192 tokens' largest and the kernel by the row's: it can
    # fall a bin, 1/17 nat, apart)
    check(f"{kind}: the verifier's rows", share < 2e-2 and d["near"] >= 0.999 * d["kept"] and
          d["extra"] <= 0.1 * max(d["kept"], 1) + d["rows"] and d["other"] == 0,
          f"({d['kept']} logits kept in both, {100 * share:.2f}% not bit-equal, {d['kept'] - d['near']} more than a unit "
          f"off; {d['extra']} kept in one only; other slots touched: {d['other']})")

# ---- 2b. fewer positions than four: the four-position launches' first ones
bad = rnds = 0
for few in (1, 2, 3):
    for R in (1, 2, 5, 8):
        for kind in ("greedy", "T 1", "T 0.7 top-p 0.8"):
            inputs(R, pad=R > 2)
            settings(kind)
            ours(R)
            torch.cuda.synchronize()
            t0, v0 = tok.clone(), values.clone()
            rows = (torch.arange(R, device=dev)[:, None] * n + torch.arange(few, device=dev)).view(-1)
            b2, i2, p2 = base[rows].contiguous(), idx[rows].contiguous(), pos[rows].contiguous()
            values.fill_(7.0)
            tok.fill_(-5)
            C.select(st, b2, i2, values, few)
            C.draft(st, R, w1, w2, ids, anchor, tok, i2, p2, temp, seeds, topp, topk, values, n=few)
            torch.cuda.synchronize()
            used = [s for s in idx[:R * n:n].tolist() if s >= 0]
            ok = torch.equal(tok[:R, :few], t0[:R, :few]) and bool((tok[:, few:] == -5).all()) and \
                torch.equal(values[used, :few].view(torch.int16), v0[used, :few].view(torch.int16)) and \
                bool((values[used, few:] == 7.0).all())
            bad += not ok
            rnds += 1
check("fewer positions: the four-position launches' first drafts and rows, bit for bit", bad == 0, f"({bad} of {rnds} differ)")

# ---- 3. repeated launches, graph replays
inputs(1)
settings("T 1")
ours(1)
t0, v0 = tok.clone(), values.clone()
ours(1)
check("the same launches twice: the same bits", torch.equal(t0, tok) and torch.equal(v0.view(torch.int16), values.view(torch.int16)))
graphs = {}
for R in (1, 4):
    inputs(R)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        ours(R)
    graphs[R] = gr
bad = 0
for rnd in range(40):
    R = (1, 4)[rnd % 2]
    inputs(R)
    settings(("T 1", "T 0.7 top-p 0.8", "greedy")[rnd % 3])
    ours(R)
    torch.cuda.synchronize()
    t0, v0 = tok.clone(), values.clone()
    values.fill_(7.0)
    tok.fill_(-1)
    graphs[R].replay()
    torch.cuda.synchronize()
    bad += int(not torch.equal(t0[:R], tok[:R])) + int(not torch.equal(v0.view(torch.int16), values.view(torch.int16)))
check("40 graph replays on other inputs equal the eager launches", bad == 0, f"({bad} differ)")
check("no wait given up, every counter back at 0", int(st.err) == 0 and int(st.done.abs().sum()) == 0 and
      int(st.turn) == 0)

# ---- 4. time


def timed(f, k=300):
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    out = []
    for _ in range(k):
        e0.record()
        f()
        e1.record()
        e1.synchronize()
        out.append(1e3 * e0.elapsed_time(e1))
    out.sort()
    return out[k // 2]


inputs(1)
row = {}
for kind in ("T 1", "T 0.7 top-p 0.8"):
    settings(kind)
    stock = torch.cuda.CUDAGraph()
    with torch.cuda.graph(stock):
        prev = ids[anchor[:1]]
        for i in range(n):
            lg = base[:n].view(1, n, V)[:, i] + torch.nn.functional.linear(w1[prev], w2)
            P.apply(lg, idx[i:i + 1], temp, topp, topk, scratch, False)
            prev = gumbel_sample(lg, idx[i:i + 1], temp, seeds, pos[i:i + 1] - 1, apply_temperature=True, is_drafting=True,
                                 logits_cache=values, logits_cache_col=cols[i])
            tok[:1, i] = prev
    sel = torch.cuda.CUDAGraph()
    with torch.cuda.graph(sel):
        C.select(st, base[:n], idx, values)
    print(f"  {kind}, one conversation, us: vLLM's loop {timed(stock.replay):.1f}, on candidates {timed(graphs[1].replay):.1f} "
          f"(of it the selection {timed(sel.replay):.1f}); four conversations {timed(graphs[4].replay):.1f}", flush=True)
inputs(8)
settings("T 1")
out = []
for few in (4, 2, 1):
    gr = torch.cuda.CUDAGraph()
    b2 = base[:8 * few]
    with torch.cuda.graph(gr):
        C.select(st, b2, idx, values, few)
        C.draft(st, 8, w1, w2, ids, anchor, tok, idx, pos, temp, seeds, topp, topk, values, n=few)
    out.append(f"{few} drafts each {timed(gr.replay):.1f}")
print(f"  T 1, eight conversations, us: {', '.join(out)}", flush=True)
print("DRAFT CAND: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
