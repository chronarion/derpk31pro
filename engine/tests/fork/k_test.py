"""K (1.5: designs C1 and C3 as a compile-time build) on the GB300: the K build of the fork's headers
(overlay/megamoe_k31_k), in the engine's form (one bank through vLLM's DeepGemmMegaMoEExperts, its coded twin attached
with k31_engine/sf6rows.attach: the fork's control block with the layer's clone table and the K31X block after it).
  0. The JIT compiles the K build (k31x.header_check on the include tree it was pointed at).
  1. C1 (all-token head), C3 (combine on few CTAs), both: the call with the flags against the call without the block,
     bit for bit, T = 1, 2, 5, 8, 16 (the all-token head's range) and 17, 64 (past it): routing over few and many rows,
     cut picks, a token with every pick cut, no pick at all (k31x_test.py's section 1 on the K build).
  2. Times (CUDA-graph replays, k31_fork_common.timeit): the call at T = 1, 5, 8, 16 without the block and with each
     flag; [the call -> an int8 GEMV of 336 CTAs] at T = 5 with C1 and C1 + C3 (C3: the GEMV's CTAs land when
     MegaMoE's leave).
env: E (128), TMAX (64), TIMING (1); k31_fork_common's MODE (fork), FORK (/overlay = the K build), FORK_VIA (copy).
Run by tests/fork/run_k.sh. Exit 0 and "K TEST: PASS".
"""
import os
import sys

os.environ["K31_MM_ALLT"] = "1"            # sf6rows.attach makes room for the K31X block and writes it
os.environ.setdefault("EXL3_I8_PDL", "1")
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k31_fork_common as c  # noqa: E402

ENGINE = os.environ.get("ENGINE", "/engine")
sys.path.insert(0, ENGINE)
from k31_engine import k31x, sf6, sf6rows, w8i  # noqa: E402

E = int(os.environ.get("E", "128"))
TMAX = int(os.environ.get("TMAX", "64"))
TIMING = os.environ.get("TIMING", "1") == "1"
dev = c.dev
g = torch.Generator(device=dev).manual_seed(16)
assert os.environ.get("MODE", "fork") == "fork" and os.environ.get("FORK_VIA", "copy") == "copy", \
    "the K build is laid over a copy of the include tree (MODE=fork FORK_VIA=copy)"
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


dg, desc = c.import_dg()
print(f"device {torch.cuda.get_device_name(0)}; headers: {desc}; nvidia-smi before: {c.smi()}", flush=True)
try:
    hdr = k31x.header_check("/tmp/k31-fork-root/include/deep_gemm")
    check("the JIT compiles the K build of the fork's headers", True, f"({hdr})")
except RuntimeError as e:
    check("the JIT compiles the K build of the fork's headers", False, str(e))
    print(f"K TEST: FAIL ['headers']", flush=True)
    sys.exit(1)
group = c.init_group(29613)
from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs  # noqa: E402

exp = c.make_experts(E, g, TMAX, "k.experts", scale_lo=120, scale_hi=123)
b4 = c.bank(exp)
symm = dg.get_symm_buffer_for_mega_moe(group, E, TMAX, c.K, c.H, c.I, activation="situ", mma_type="fp8xfp4")


class Rows:
    pass


tw = Rows()
tw.w13_weight, tw.w13_weight_scale, tw.w2_weight, tw.w2_weight_scale = b4
tw._kernel_kwargs = dict(exp._kernel_kwargs)
sf6rows.attach(tw, sf6.encode(b4[1]), sf6.encode(b4[3]))
buf, tbl = tw._k31_sf6_ctl
assert int(buf[11].item()) & k31x.CTL_BIT, "sf6rows.attach did not announce the K31X block"


def set_flags(flags):
    k31x.write(tbl, flags)


def call(x, ids, w, T, y=None):
    prepare_megamoe_inputs(x, w, ids, symm.x[:T], symm.x_sf[:T], symm.topk_idx[:T], symm.topk_weights[:T])
    if y is None:
        y = torch.empty(T, c.H, dtype=torch.bfloat16, device=dev)
    dg.fp8_fp4_mega_moe(y, (tw.w13_weight, tw.w13_weight_scale), (tw.w2_weight, tw.w2_weight_scale), symm,
                        fast_math=True, **tw._kernel_kwargs)
    return y


def inputs(T, ids):
    w_raw = torch.softmax(torch.randn(T, c.K, device=dev, generator=g), -1).float()
    x = torch.randn(T, c.H, dtype=torch.bfloat16, device=dev, generator=g)
    return x, torch.where(ids >= 0, w_raw, torch.zeros_like(w_raw))


# ------------------------------------------------------------------------------------------------ 1. C1 / C3
def t_bits():
    cases = []
    for T in (1, 2, 5, 8, 16, 17, 64):
        cases.append((T, c.make_ids(T, E, min(E, 8 * T), 16, g, "cyc"), "16 picks over few rows"))
        cases.append((T, c.make_ids(T, E, min(E, 16 * T), 11, g, "rnd"), "random, 5 picks cut"))
        if T >= 4:
            cases.append((T, c.make_ids(T, E, min(E, 8 * T), 16, g, "cutrow"), "a token with every pick cut"))
    cases.append((5, c.make_ids(5, E, 0, 0, g), "no pick at all"))
    bad = {}
    for T, ids, what in cases:
        x, w = inputs(T, ids)
        buf[11] &= ~k31x.CTL_BIT
        y0 = call(x, ids, w, T)
        buf[11] |= k31x.CTL_BIT
        for flags, name in ((k31x.ALLT, "C1"), (k31x.FEW_COMBINE, "C3"), (k31x.ALLT | k31x.FEW_COMBINE, "C1+C3")):
            set_flags(flags)
            y = call(x, ids, w, T)
            torch.cuda.synchronize()
            if not c.same(y, y0):
                bad.setdefault(name, []).append((T, what, int((y != y0).sum())))
        set_flags(0)
        y1 = call(x, ids, w, T)                       # the block with no flag: the kernel as without it
        torch.cuda.synchronize()
        if not c.same(y1, y0):
            bad.setdefault("no flag", []).append((T, what, int((y1 != y0).sum())))
    for name in ("C1", "C3", "C1+C3", "no flag"):
        check(f"{name}: the call with the block == without the block, bit for bit ({len(cases)} calls)",
              name not in bad, f"differ: {bad.get(name, [])[:4]}")


# ------------------------------------------------------------------------------------------------ 2. times
def t_time():
    lines = []
    for T in (1, 5, 8, 16):
        ids = c.make_ids(T, E, min(E, 12 * T), 16, g, "rnd")
        x, w = inputs(T, ids)
        y = torch.empty(T, c.H, dtype=torch.bfloat16, device=dev)
        res = []
        for flags, name in ((None, "base"), (k31x.ALLT, "C1"), (k31x.FEW_COMBINE, "C3"),
                            (k31x.ALLT | k31x.FEW_COMBINE, "C1+C3")):
            if flags is None:
                buf[11] &= ~k31x.CTL_BIT
            else:
                buf[11] |= k31x.CTL_BIT
                set_flags(flags)
            mn, md = c.timeit(lambda: call(x, ids, w, T, y))
            res.append(f"{name} {mn:.1f}/{md:.1f}")
        buf[11] |= k31x.CTL_BIT
        set_flags(0)
        lines.append(f"K time T={T} (us, min/median per call): " + ", ".join(res))
    T = 5
    ids = c.make_ids(T, E, 60, 16, g, "rnd")
    x, w = inputs(T, ids)
    y = torch.empty(T, c.H, dtype=torch.bfloat16, device=dev)
    up = w8i.I8W((torch.randn(7168, 3584, device=dev, generator=g) * 0.02).to(torch.bfloat16))
    n_in = torch.randn(T, 3584, device=dev, generator=g).to(torch.bfloat16)
    yo = torch.empty(T, 7168, dtype=torch.bfloat16, device=dev)

    def chain():
        call(x, ids, w, T, y)
        up(n_in, yo)
    res = []
    for flags, name in ((k31x.ALLT, "C1"), (k31x.ALLT | k31x.FEW_COMBINE, "C1+C3")):
        set_flags(flags)
        mn, md = c.timeit(chain)
        res.append(f"{name} {mn:.1f}/{md:.1f}")
    set_flags(0)
    mg = c.timeit(lambda: up(n_in, yo))
    lines.append(f"K time T=5, [call -> int8 GEMV 7168x3584 (336 CTAs)] (us): " + ", ".join(res) +
                 f"; the GEMV alone {mg[0]:.1f}/{mg[1]:.1f}")
    for ln in lines:
        print(ln, flush=True)


t_bits()
if TIMING:
    t_time()
print(f"nvidia-smi after: {c.smi()}", flush=True)
print(f"K TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}", flush=True)
sys.exit(1 if fails else 0)
