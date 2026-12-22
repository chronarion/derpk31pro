"""MegaMoE's output bytes at this service's sizes, launched as the engine launches it: the build served today
(overlay/megamoe_k31) against another build of the same two headers, for K31_MM_K2=1 K31_MM_K2D=1 K31_MM_LEAN=1
overlay/megamoe_k31_k2d with "#define DRP_LEAN 15" in front (as k31.sh mounts it; docs/mm-decode-trim.md).

One process is one build (ARM; k31_fork_common's FORK and DEFINES, FORK_VIA=copy). The first (ARM=served) writes every
output to REF; every other one makes the same inputs and compares its outputs with them, byte for byte.

As the engine: one symmetric buffer for 4,096 rows (K31_MEGAMOE_ROWS) and the largest layer, a view on it for every other
expert count (hook._get_symm_buffer); rows with 6-bit scale codes and the fork's control block (sf6rows.attach: no host
rows, the picks counted at words 16..); vLLM's prepare kernel before every call; programmatic launches on. Three layer
sizes, the most, the least and the median of hbm-map-256k-final-sf6.json with the 128 staging rows: 506, 174 and 223.
  decode   T = 1 to 64 rows (a request's 5 to 8, a joint call's up to 40, 64 at 7 drafts), a CUDA graph for each T and
           routing: the three layers one after another on the one buffer. few: 1 to 9 experts a call, rows without a
           pick among them. usual: 3 to 10 of a row's 16 picks exact, 12 to 30 experts at 5 rows. none (a few T): the
           second layer has no pick at all, the third runs on the counters that call leaves. In every other graph a
           matrix product on a stream of its own starts beside each call, as the shared experts' kernel does. Each
           graph's calls run once eagerly, then REPS replays; the outputs of all must be the same bytes
  prompt   T = 1 to 64 and pieces of up to 4,096 rows (from 512 on the median layer only), eager, twice each. first: a
           first round, all 16 picks of a row over resident and staged rows. later: a later round, 0 to 8 picks a row
           over the 128 staging rows alone
Every call's pick counts (the residency's scores come from them) are compared with the routing's own.
Lines ("MMB" first): one a section, "MMB DIFF ..." for what differs, "MMB <arm> VERDICT: ...". Exit 0: every output equal,
every count right; 2: not; 1: an error.
env: ARM (served), REF (/tmp/mm_bytes_ref.pt), ROWS (506,174,223), TMAX (4096), TS (1-64), BIG (65,100,143,144,200,300,512,
1024,2048,4096), REPS (4), SEED (0), ENGINE (/engine); k31_fork_common.import_dg's. Run by run_mm_bytes.sh."""
import hashlib
import importlib
import os
import sys
import time

os.environ.setdefault("MODE", "fork")
os.environ.setdefault("FORK_VIA", "copy")
os.environ.setdefault("PDL", "1")
os.environ["K31_SF6"] = "1"
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k31_fork_common as c  # noqa: E402

ENGINE = os.environ.get("ENGINE", "/engine")
sys.path.insert(0, ENGINE)
os.environ.setdefault("K31_ENGINE_DIR", ENGINE)
from k31_engine import sf6, sf6rows  # noqa: E402
from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs  # noqa: E402

ARM = os.environ.get("ARM", "served")
REF = os.environ.get("REF", "/tmp/mm_bytes_ref.pt")
ROWS = [int(v) for v in os.environ.get("ROWS", "506,174,223").split(",")]
TMAX = int(os.environ.get("TMAX", "4096"))
_a, _b = (os.environ.get("TS", "1-64").split("-") + [""])[:2]
TS = list(range(int(_a), int(_b or _a) + 1))
BIG = [int(v) for v in os.environ.get("BIG", "65,100,143,144,200,300,512,1024,2048,4096").split(",") if v]
REPS = int(os.environ.get("REPS", "4"))
SEED = int(os.environ.get("SEED", "0"))
STAGED = 128                                     # the staging rows, a layer's first
dev = c.dev
t0 = time.time()
dg, desc = c.import_dg()
sf6rows.check_fork("/tmp/k31-fork-root")
group = c.init_group(29651)
print(f"MMB {ARM}: {torch.cuda.get_device_name(0)}; {desc}", flush=True)
exp = c.make_experts(max(ROWS), torch.Generator(device=dev).manual_seed(SEED), TMAX, "mmb.experts")
bank = c.bank(exp)
codes = sf6.encode(bank[1]), sf6.encode(bank[3])
base = dg.get_symm_buffer_for_mega_moe(group, max(ROWS), TMAX, c.K, c.H, c.I, activation="situ", mma_type="fp8xfp4")
mega_mod = importlib.import_module(dg.__name__ + ".mega")


class Layer:
    """a MoE layer of n experts: the bank's first n rows, coded scales, its view of the one symmetric buffer"""

    def __init__(self, n):
        self.n = n
        self.w13_weight, self.w13_weight_scale, self.w2_weight, self.w2_weight_scale = [t[:n] for t in bank]
        self._kernel_kwargs = dict(exp._kernel_kwargs)
        sf6rows.attach(self, codes[0][:n], codes[1][:n])
        self.counts = self._k31_sf6_ctl[0][sf6rows.HDR:]
        self.symm = base if n == max(ROWS) else mega_mod.SymmBuffer(
            base.group, n, TMAX, c.K, c.H, c.I, 0, mma_type="fp8xfp4", activation="situ", base=base)

    def prep(self, x, ids, w):
        T, s = x.shape[0], self.symm
        prepare_megamoe_inputs(x, w, ids, s.x[:T], s.x_sf[:T], s.topk_idx[:T], s.topk_weights[:T])

    def mega(self, y):
        dg.fp8_fp4_mega_moe(y, (self.w13_weight, self.w13_weight_scale), (self.w2_weight, self.w2_weight_scale), self.symm,
                            fast_math=True, **self._kernel_kwargs)


layers = [Layer(n) for n in ROWS]
print(f"MMB {ARM}: layers of {ROWS} experts on one buffer of {base.buffer.nbytes / 2**20:.0f} MiB for "
      f"{base.num_max_tokens_per_rank} rows; ready after {time.time() - t0:.0f} s", flush=True)


def draw(T, pool, lo, hi, gc):
    """[T, 16] rows of `pool` (a CPU tensor of row numbers): lo to hi distinct ones a row at random slots, -1 elsewhere"""
    n = pool.numel()
    pos = torch.rand(T, max(n, c.K), generator=gc).argsort(1)[:, :c.K]
    ids = torch.where(pos < n, pool[pos.clamp_max(n - 1)], torch.full_like(pos, -1))
    v = torch.randint(lo, hi + 1, (T, 1), generator=gc)
    ids = torch.where(torch.arange(c.K)[None] < v, ids, torch.full_like(ids, -1))
    return ids.gather(1, torch.rand(T, c.K, generator=gc).argsort(1))


def case(name, T, n, kind):
    """x, ids, w of one call and the picks it must count; from the case's name alone, so the same in every process"""
    s = int(hashlib.sha256(f"{SEED} {name}".encode()).hexdigest()[:12], 16)
    gc = torch.Generator().manual_seed(s)
    rows = torch.randperm(n, generator=gc)
    if kind == "few":
        ids = draw(T, rows[:1 + T % 9], 0, 6, gc)
    elif kind == "usual":
        ids = draw(T, rows[:min(n, 3 * T + 15)], 3, 10, gc)
    elif kind == "none":
        ids = torch.full((T, c.K), -1, dtype=torch.int64)
    elif kind == "first":
        ids = draw(T, rows, 16, 16, gc)
    else:                                        # later
        ids = draw(T, torch.randperm(STAGED, generator=gc), 0, 8, gc)
    ids = ids.to(dev)
    x, w = c.make_inputs(T, ids, torch.Generator(device=dev).manual_seed(s))
    return x, ids, w, torch.bincount(ids[ids >= 0].flatten(), minlength=n).to(torch.int32)


ref = torch.load(REF) if ARM != "served" else {}
new, seen = {}, {"outputs": 0, "calls": 0, "equal": 0, "differ": 0, "unsteady": 0, "counts": 0, "inputs": 0, "nonfinite": 0}
said = 0


def say(text):
    global said
    said += 1
    if said <= 40:
        print(f"MMB DIFF {ARM} {text}", flush=True)


def judge(name, inputs, y, first, again):
    """one call's output y: `again` (the case ran before in this process): against `first`; else kept, or compared with REF"""
    x, ids, w, want = inputs
    seen["calls"] += 1
    if again:
        if not c.same(y, first):
            seen["unsteady"] += 1
            say(f"{name}: a repeat gave other bytes")
        return
    seen["outputs"] += 1
    if not bool(torch.isfinite(y.float()).all()):
        seen["nonfinite"] += 1
        say(f"{name}: not finite")
    key = hashlib.sha256(b"".join(t.cpu().view(torch.uint8).numpy().tobytes() for t in (x, ids, w))).hexdigest()
    out = c.bits(y).cpu().clone()
    if ARM == "served":
        new[name] = (key, out)
        return
    if name not in ref or ref[name][0] != key:
        seen["inputs"] += 1
        say(f"{name}: the served build ran other inputs")
    elif torch.equal(ref[name][1], out):
        seen["equal"] += 1
    else:
        seen["differ"] += 1
        a, b = ref[name][1].view(torch.bfloat16).float(), out.view(torch.bfloat16).float()
        r = (ref[name][1] != out).any(1)
        say(f"{name}: {int(r.sum())} of {len(r)} rows differ (first {int(r.nonzero()[0])}), at most {float((a - b).abs().max()):.3e} "
            f"on values up to {float(a.abs().max()):.3e}")


def count(name, layer, want):
    if not torch.equal(layer.counts, want):
        seen["counts"] += 1
        say(f"{name}: the picks counted differ from the routing's in {int((layer.counts != want).sum())} rows")


def line(what, t):
    print(f"MMB {ARM} {what}: {seen['outputs']} outputs of {seen['calls']} calls so far"
          + ("" if ARM == "served" else f", {seen['equal']} equal to the served build's, {seen['differ']} not")
          + f"; repeats that differ {seen['unsteady']}, wrong counts {seen['counts']}; {time.time() - t:.0f} s", flush=True)


# ---- decode: CUDA graphs of the three layers
side = torch.cuda.Stream()
MA, MB = (torch.randn(1536, 1536, dtype=torch.bfloat16, device=dev, generator=torch.Generator(device=dev).manual_seed(i)) for i in (1, 2))
MC = torch.empty(1536, 1536, dtype=torch.bfloat16, device=dev)
YS = [torch.empty(max(TS), c.H, dtype=torch.bfloat16, device=dev) for _ in layers]
t, graphs, joint = time.time(), 0, 0
for T in TS:
    for kind in ("few", "usual") + (("none",) if T in (1, 2, 5, 8, 16, 17, 40, 64) else ()):
        kinds = [kind] * len(layers) if kind != "none" else ["usual", "none"] + ["usual"] * (len(layers) - 2)
        names = [f"decode T={T} {kind} layer {i} ({m.n} experts, {k})" for i, (m, k) in enumerate(zip(layers, kinds))]
        cur = [case(nm, T, m.n, k) for nm, m, k in zip(names, layers, kinds)]
        ys = [y[:T] for y in YS]
        beside = (T + (kind == "usual")) % 2 == 1
        graphs, joint = graphs + 1, joint + beside

        def chain():
            main = torch.cuda.current_stream()
            for m, (x, ids, w, _), y in zip(layers, cur, ys):
                m.prep(x, ids, w)
                if beside:                       # as the shared experts' kernel: on the SMs when MegaMoE starts
                    side.wait_stream(main)
                    with torch.cuda.stream(side):
                        torch.mm(MA, MB, out=MC)
                m.mega(y)
                if beside:
                    main.wait_stream(side)

        firsts = None
        for i in range(REPS + 1):
            if i == 1:
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    chain()
            for m, y in zip(layers, ys):
                m.counts.zero_()
                y.fill_(float("nan"))
            torch.cuda.synchronize()
            chain() if i == 0 else gr.replay()
            torch.cuda.synchronize()
            for nm, m, inp, y, fi in zip(names, layers, cur, ys, firsts or ys):
                judge(nm, inp, y, fi, i > 0)
                count(nm, m, inp[3])
            if i == 0:
                firsts = [y.clone() for y in ys]
        del gr
line(f"decode, {TS[0]} to {TS[-1]} rows ({graphs} graphs, {joint} with a product beside each call, {REPS} replays each)", t)

# ---- prompt: eager calls
t = time.time()
for T in TS + BIG:
    if T == (BIG + [0])[0]:
        line(f"prompt pieces of {TS[0]} to {TS[-1]} rows", t)
        t = time.time()
    for i, m in enumerate(layers):
        if T >= 512 and i != len(layers) - 1:
            continue
        for kind in ("first", "later"):
            nm = f"prompt T={T} {kind} round, layer {i} ({m.n} experts)"
            inp = case(nm, T, m.n, kind)
            first = None
            for again in (False, True):
                m.counts.zero_()
                y = torch.empty(T, c.H, dtype=torch.bfloat16, device=dev)
                m.prep(*inp[:3])
                m.mega(y)
                torch.cuda.synchronize()
                judge(nm, inp, y, first, again)
                count(nm, m, inp[3])
                first = y
if BIG:
    line(f"prompt pieces of {BIG[0]} to {BIG[-1]} rows", t)
if ARM == "served":
    torch.save(new, REF)
bms = {n: sorted({int(dg.get_block_m_for_mega_moe(1, n, base.num_max_tokens_per_rank, T, c.K, "fp8xfp4")) for T in TS + BIG
                  if T < 512 or n == ROWS[-1]}) for n in ROWS}
bad = sum(seen[k] for k in ("differ", "unsteady", "counts", "inputs", "nonfinite"))
missing = len(ref) - seen["outputs"] if ARM != "served" else 0
print(f"MMB {ARM} VERDICT: " + (("every output written" if ARM == "served" else "ALL EQUAL to the served build's") if not bad and not missing else
      f"{seen['differ']} outputs DIFFER, {seen['unsteady']} repeats differ, {seen['counts']} wrong counts, {seen['inputs']} other inputs, "
      f"{seen['nonfinite']} not finite, {missing} not run")
      + f" ({seen['outputs']} outputs, {seen['calls']} calls; BLOCK_M by layer size {bms}; {time.time() - t0:.0f} s; peak "
      f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)", flush=True)
sys.exit(2 if bad or missing else 0)
