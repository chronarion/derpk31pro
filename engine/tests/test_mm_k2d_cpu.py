"""CPU checks of K2D (DerpK31Duo 1.6 item 6, MegaMoE's decode code trimmed: overlay/megamoe_k31_k2d, made by
overlay/make_k2d.py from overlay/megamoe_k31_k2; docs/mm-decode-trim.md), no GPU:
  0. The switch: both K2D headers without their K2D blocks (the lines from "// K2D>> K31_MM_K2D" to "// <<K2D") are
     overlay/megamoe_k31_k2's byte for byte; every block is closed, non-empty and balances its own #if / #endif, but for
     replacements: a block that ends in "#else" is followed, after the replaced lines, by one that starts with "#endif"; the
     kernel header defaults DRP_K2D to make_k2d.DEFAULT_BITS, the scheduler header to 0 (any other kernel that includes
     it); the K2 headers carry no K2D text; make_k2d.py run again writes the same two files.
  1. The task lookup (bit 2): K2's create_task (an inclusive scan in every 32-expert chunk) and K2D's (one reduction per
     chunk, one scan in the chunk that holds the block), modelled lane by lane, give the same task info (expert, block
     in the expert, valid rows) for every pool block of random calls and for blocks past the call's (E 174 / 223 / 388 /
     506, BLOCK_M 16 / 32, 1-64 rows of 16 picks and prompt-tail sizes up to 759 rows, experts with no rows).
  2. With nvcc (the image's CUDA 13, sm_103f, the JIT's flags; served instantiations from the engine's JIT cache):
     DRP_K2D = 0 compiles to K2's code (the kernel's .text equal byte for byte) at the served decode instantiation
     (E 223, BLOCK_M 16); K2D's default compiles to K2's code at a prompt instantiation (E 223, BLOCK_M 192: the trims
     are the decode instantiations' alone), and so it does with DRP_GATE_LATE=1 and DRP_LEAN=15 (K31_MM_GATE_LATE,
     K31_MM_LEAN: the decode instantiation compiles to other code with each); every bit compiles; the .text sizes, K2
     against K2D. K2D_NVCC=0 skips,
     =1 (default) the three checks above, =full every bit set at E 223 BLOCK_M 16 and K2 / K2D at E 174 / 223 / 388 /
     506 x BLOCK_M 16 / 32 (unit MMTS: its summary line starts "K2D SIZES"); =warm bit 8 (the epilogue's dry pass): K2,
     DRP_K2D 2, 10 and 11 at E 223 BLOCK_M 16, K2 and 10 at E 506 BLOCK_M 16 and at E 223 BLOCK_M 192 (bit 8 must leave a
     prompt instantiation's code as K2's), with cuobjdump -res-usage (registers, stack, local memory) per build; the
     cubins go to K2D_CUBINS when set (unit WARMS disassembles them: spills by warp role). JOBS parallel compiles (default 4).
     Skipped (said so) where nvcc or the include tree is missing.
  python3 tests/test_mm_k2d_cpu.py      (in the image for part 2; torch is not needed)"""
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OVERLAY = os.path.join(HERE, "..", "overlay")
K2INC = os.path.join(OVERLAY, "megamoe_k31_k2", "include", "deep_gemm")
K2DINC = os.path.join(OVERLAY, "megamoe_k31_k2d", "include", "deep_gemm")
IMPLS, SCHED = "impls/sm100_fp8_fp4_mega_moe_situ.cuh", "scheduler/mega_moe.cuh"
BEGIN, END = "// K2D>> K31_MM_K2D", "// <<K2D"
DGI = "/usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include"
NVCC = "/usr/local/cuda/bin/nvcc"
sys.path.insert(0, OVERLAY)
import make_k2d  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def strip_k2d(text):
    """(the text without its K2D blocks, the blocks' line lists); raises on an unclosed or nested block"""
    out, blocks, cur = [], [], None
    for line in text.splitlines(keepends=True):
        s = line.strip()
        if s == BEGIN:
            assert cur is None, "nested K2D block"
            cur = []
            continue
        if s == END:
            assert cur is not None, "K2D block end without a start"
            blocks.append(cur)
            cur = None
            continue
        (out if cur is None else cur).append(line)
    assert cur is None, "unclosed K2D block"
    return "".join(out), blocks


def t_switch():
    for rel, default in ((IMPLS, make_k2d.DEFAULT_BITS), (SCHED, 0)):
        dtext, ktext = open(os.path.join(K2DINC, rel)).read(), open(os.path.join(K2INC, rel)).read()
        try:
            text, blocks = strip_k2d(dtext)
            ok = text == ktext and blocks and min(len(b) for b in blocks) > 0
        except AssertionError as e:
            ok, blocks = False, [str(e)]
        check(f"{rel}: the K2D build without its K2D blocks = overlay/megamoe_k31_k2's, byte for byte", ok,
              f"({len(blocks)} blocks, {sum(len(b) for b in blocks)} lines)")
        bad, opened, n_rep = [], False, 0                     # (replacements paired as test_mm_k2_cpu.py checks K2's)
        for b in blocks:
            depth, body = 0, [x.strip() for x in b if x.strip() and not x.strip().startswith("//")]
            if body and body[0] == "#endif" and opened:
                opened, n_rep, body = False, n_rep + 1, body[1:]
            elif opened:
                bad.append("a block inside a replacement")
            for x in body:
                if x.startswith("#if"):
                    depth += 1
                elif x.startswith("#endif"):
                    depth -= 1
                if depth < 0:
                    break
            if depth == 1 and body[-1] == "#else":
                opened, depth = True, 0
            if depth != 0:
                bad.append("".join(b[:2])[:60])
        if opened:
            bad.append("an open replacement")
        m = re.search(r"#ifndef DRP_K2D\n#define DRP_K2D (\d+)\n#endif\n", dtext)
        check(f"{rel}: blocks balance, replacements pair up; DRP_K2D defaults to {default}",
              not bad and m is not None and int(m.group(1)) == default, f"({n_rep} replacements; {bad[:3]})")
        check(f"{rel}: the K2 header has no K2D text", "K2D" not in ktext)
    with tempfile.TemporaryDirectory() as d:
        make_k2d.main(K2INC, d)
        same = all(open(os.path.join(d, rel)).read() == open(os.path.join(K2DINC, rel)).read() for rel in (IMPLS, SCHED))
    check("make_k2d.py writes the committed K2D headers again", same)


# ---------------------------------------------------------------- 1. the task lookup
def lanes(counts):
    n_chunks = -(-len(counts) // 32)
    return [[counts[i * 32 + l] if i * 32 + l < len(counts) else 0 for l in range(32)] for i in range(n_chunks)]


def create_task_k2(counts, m, block_m):
    """K2's create_task, lane by lane: (local_expert_idx, m_block_idx, valid_m)"""
    E = len(counts)
    res = (0, 0, 0)
    block_offset = 0
    for i, ln in enumerate(lanes(counts)):
        nb = [-(-n // block_m) for n in ln]
        incl = [sum(nb[:l + 1]) for l in range(32)]
        off = [block_offset + incl[l] - nb[l] for l in range(32)]
        owner = [i * 32 + l < E and off[l] <= m < off[l] + nb[l] for l in range(32)]
        if any(owner):
            o = owner.index(True)
            mb = m - off[o]
            res = (i * 32 + o, mb, min(ln[o] - mb * block_m, block_m))
        block_offset += incl[31]
    return res


def create_task_k2d(counts, m, block_m):
    """K2D's (bit 2): one reduction per chunk, one scan in the chunk that holds block m"""
    E = len(counts)
    base, hit_base, hit_i, hit_ln, found = 0, 0, 0, None, False
    for i, ln in enumerate(lanes(counts)):
        total = sum(-(-n // block_m) for n in ln) & 0xFFFFFFFF
        here = (not found) and m < base + total
        if here:
            hit_base, hit_i, hit_ln = base, i, ln
        found = found or here
        base += total
    if not found:
        return (0, 0, 0)
    nb = [-(-n // block_m) for n in hit_ln]
    incl = [sum(nb[:l + 1]) for l in range(32)]
    off = [hit_base + incl[l] - nb[l] for l in range(32)]
    owner = [hit_i * 32 + l < E and off[l] <= m < off[l] + nb[l] for l in range(32)]
    if not any(owner):
        return (0, 0, 0)
    o = owner.index(True)
    mb = m - off[o]
    return (hit_i * 32 + o, mb, min(hit_ln[o] - mb * block_m, block_m))


def t_scan():
    rng = random.Random(11)
    n_calls = n_tasks = bad = 0
    for E in (174, 223, 388, 506):
        for block_m in (16, 32):
            for _ in range(60):
                rows = rng.choice([1, 5, 8, 16, 24, 40, 64, 100, 143, 300, 759])
                counts = [0] * E
                for _ in range(rows):
                    for e in rng.sample(range(E), 16):
                        if rng.random() < 0.9:
                            counts[e] += 1
                if rng.random() < 0.3:              # a call with a few heavy experts
                    for e in rng.sample(range(E), 3):
                        counts[e] += rng.randint(16, 200)
                total = sum(-(-n // block_m) for n in counts)
                n_calls += 1
                for m in list(range(total)) + [total, total + 1, total + 7]:
                    n_tasks += 1
                    a, b = create_task_k2(counts, m, block_m), create_task_k2d(counts, m, block_m)
                    if a != b:
                        bad += 1
                        if bad <= 3:
                            print(f"  differ: E {E} BLOCK_M {block_m} block {m}: K2 {a}, K2D {b}")
    check("the task lookup: K2D's (bit 2) = K2's for every pool block of random calls and past them", bad == 0,
          f"({n_calls} calls, {n_tasks} lookups, {bad} differ)")


# ---------------------------------------------------------------- 2. nvcc
def sections(path):
    d = open(path, "rb").read()
    shoff, = struct.unpack_from("<Q", d, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", d, 0x3A)
    hdrs = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * shentsize) for i in range(shnum)]
    stro = hdrs[shstrndx][4]
    out = {}
    for h in hdrs:
        name = d[stro + h[0]: d.index(b"\0", stro + h[0])].decode()
        out[name] = d[h[4]: h[4] + h[5]] if h[1] != 8 else b""
    return out


# served instantiations (the engine's JIT cache at K31_MEGAMOE_ROWS=4096): kNumMaxTokensPerRank 5760, top-16, 152 SMs, FP4 weights;
# a layer has 174 experts (46 resident and 128 staging slots) to 506, 223 at the median
ARGS = {
    (223, 16): "5760, 3584, 3072, 223, 0, 16, 16, 128, 128, 8, 8, 128, 128, 65280, 1044480, 11",
    (223, 32): "5760, 3584, 3072, 223, 0, 16, 32, 128, 128, 16, 16, 128, 128, 65280, 1044480, 10",
    (174, 16): "5760, 3584, 3072, 174, 0, 16, 16, 128, 128, 8, 8, 128, 128, 59520, 952320, 11",
    (388, 16): "5760, 3584, 3072, 388, 0, 16, 16, 128, 128, 8, 8, 128, 128, 80640, 1290240, 11",
    (506, 16): "5760, 3584, 3072, 506, 0, 16, 16, 128, 128, 8, 8, 128, 128, 92160, 1474560, 11",
    (506, 32): "5760, 3584, 3072, 506, 0, 16, 32, 128, 128, 16, 16, 128, 128, 92160, 1474560, 10",
    (223, 192): "5760, 3584, 3072, 223, 0, 16, 192, 128, 128, 32, 32, 256, 128, 65280, 1044480, 6",
}
TAIL = ", 3584, 128, 128, 256, 152, 1, 0x1p+2f, 0x1.9p+4f, true, cutlass::detail::float_e2m1_unpacksmem_t"
KERNEL_CU = """
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_situ.cuh>
using namespace deep_gemm;
static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_mega_moe_situ_impl<%s>);
};
"""
FLAGS = ["--cubin", "--gpu-architecture=sm_103f", "-O3", "--compiler-options=-O3",
         "--ptxas-options=--register-usage-level=10", "-std=c++20", "--compiler-options=-fPIC",
         "--compiler-options=-fconcepts", "--expt-relaxed-constexpr", "--expt-extended-lambda",
         "--diag-suppress=39,161,174,177,186,940", "--compiler-options=-Wno-deprecated-declarations,-Wno-abi"]


def t_compile():
    mode = os.environ.get("K2D_NVCC", "1")
    if mode == "0":
        print("SKIP nvcc checks: K2D_NVCC=0", flush=True)
        return
    if not (os.path.exists(NVCC) and os.path.isdir(DGI)):
        print(f"SKIP nvcc checks: no {NVCC} or {DGI} here (run in the kimi-k31 image)", flush=True)
        return
    D = make_k2d.DEFAULT_BITS
    G = f"{D}\n#define DRP_GATE_LATE 1"          # (K31_MM_GATE_LATE=1, K31_MM_LEAN=1 on the default bits)
    LN = f"{D}\n#define DRP_LEAN 15"
    jobs = [("k2", (223, 16), None), ("k2d0", (223, 16), 0), (f"k2d{D}", (223, 16), D), (f"k2d{D}g1", (223, 16), G),
            (f"k2d{D}l", (223, 16), LN), (f"k2d{D}g1l", (223, 16), G + "\n#define DRP_LEAN 15"),
            ("k2", (223, 192), None), (f"k2d{D}", (223, 192), D), (f"k2d{D}g1l", (223, 192), G + "\n#define DRP_LEAN 15")]
    if mode == "warm":
        jobs = [("k2", (223, 16), None), ("k2d2", (223, 16), 2), ("k2d10", (223, 16), 10), ("k2d11", (223, 16), 11),
                ("k2", (506, 16), None), ("k2d10", (506, 16), 10), ("k2", (223, 192), None), ("k2d10", (223, 192), 10)]
    if mode == "full":
        jobs += [(f"k2d{b}", (223, 16), b) for b in (1, 3, 6, 7) if b != D]
        jobs += [(f"k2d{D}l{b}", (223, 16), f"{D}\n#define DRP_LEAN {b}") for b in (1, 2, 4, 7, 8)] + [(f"k2d{D}g1l", (506, 32), G + "\n#define DRP_LEAN 15")]
        for key in ((223, 32), (174, 16), (388, 16), (506, 16), (506, 32)):
            jobs += [("k2", key, None), (f"k2d{D}", key, D)]
    njobs = int(os.environ.get("JOBS", "4"))
    text, secs_t, res = {}, {}, {}
    with tempfile.TemporaryDirectory() as d:
        pending, running = list(jobs), []

        def start(job):
            tag, key, bits = job
            root = os.path.join(d, f"{tag}-e{key[0]}-m{key[1]}")
            shutil.copytree(DGI, os.path.join(root, "inc"))
            src_inc = K2INC if bits is None else K2DINC
            for rel in (IMPLS, SCHED):
                shutil.copyfile(os.path.join(src_inc, rel), os.path.join(root, "inc", "deep_gemm", rel))
            src = os.path.join(root, "kernel.cu")
            open(src, "w").write((f"#define DRP_K2D {bits}\n" if bits is not None else "") + KERNEL_CU % (ARGS[key] + TAIL))
            p = subprocess.Popen(["nice", "-n", "19", NVCC, src, "--output-file", os.path.join(root, "k.cubin"), *FLAGS,
                                  "--include-path", os.path.join(root, "inc")],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            return (job, root, p, time.time())

        while pending or running:
            while pending and len(running) < njobs:
                running.append(start(pending.pop(0)))
            time.sleep(1)
            for r in list(running):
                job, root, p, t0 = r
                if p.poll() is None:
                    if time.time() - t0 > 1500:
                        p.kill()
                    continue
                running.remove(r)
                out = p.stdout.read()
                tag, key, bits = job
                ok = p.returncode == 0
                if ok:
                    secs = sections(os.path.join(root, "k.cubin"))
                    text[(tag, key)] = b"".join(v for k, v in sorted(secs.items()) if k.startswith(".text"))
                    secs_t[(tag, key)] = time.time() - t0
                    if mode == "warm":
                        ru = subprocess.run(["/usr/local/cuda/bin/cuobjdump", "-res-usage", os.path.join(root, "k.cubin")],
                                            capture_output=True, text=True).stdout
                        m = re.search(r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", ru)
                        res[(tag, key)] = m.groups() if m else ("?",) * 4
                        out_dir = os.environ.get("K2D_CUBINS", "")
                        if out_dir:
                            os.makedirs(out_dir, exist_ok=True)
                            shutil.copyfile(os.path.join(root, "k.cubin"), os.path.join(out_dir, f"{tag}-e{key[0]}-m{key[1]}.cubin"))
                check(f"nvcc compiles E {key[0]} BLOCK_M {key[1]} ({tag})", ok,
                      f"({len(text.get((tag, key), b''))} bytes of code, {time.time() - t0:.0f} s)" if ok else out[-800:])
    k = lambda tag, key: text.get((tag, key))  # noqa: E731
    if mode == "warm":
        eqw = k("k2", (223, 192)) is not None and k("k2", (223, 192)) == k("k2d10", (223, 192))
        check("DRP_K2D = 10 (bit 8 on): a prompt instantiation's code equals K2's byte for byte (E 223, BLOCK_M 192)", eqw)
        rows = [f"{t}/E{kk[0]}/BM{kk[1]} {len(text[(t, kk)]) / 1024:.1f} KB REG {res[(t, kk)][0]} STACK {res[(t, kk)][1]} "
                f"LOCAL {res[(t, kk)][3]}" for t, kk in sorted(text) if (t, kk) in res]
        print("K2D WARM SIZES: prompt equal with bit 8: " + ("yes" if eqw else "NO") + "; " + "; ".join(rows), flush=True)
        return
    eq0 = k("k2", (223, 16)) is not None and k("k2", (223, 16)) == k("k2d0", (223, 16))
    check("DRP_K2D = 0: the served decode instantiation's code equals K2's byte for byte (E 223, BLOCK_M 16)", eq0)
    eqp = k("k2", (223, 192)) is not None and k("k2", (223, 192)) == k(f"k2d{D}", (223, 192))
    check(f"DRP_K2D = {D} (the default): a prompt instantiation's code equals K2's byte for byte (E 223, BLOCK_M 192)", eqp)
    dec = [k(t, (223, 16)) for t in (f"k2d{D}", f"k2d{D}g1", f"k2d{D}l", f"k2d{D}g1l")]
    check("DRP_GATE_LATE = 1, DRP_LEAN = 15 and both: other code each at the served decode instantiation, K2's byte for byte "
          "at the prompt one", None not in dec and len(set(dec)) == 4 and k(f"k2d{D}g1l", (223, 192)) == k("k2", (223, 192)))
    rows = []
    for key in sorted({key for _, key in text}):
        base = k("k2", key)
        for tag in sorted({t for t, kk in text if kk == key and t != "k2"}):
            if base is not None and k(tag, key) is not None:
                a, b = len(base), len(k(tag, key))
                rows.append(f"E{key[0]}/BM{key[1]} {tag} {a / 1024:.1f}->{b / 1024:.1f} KB ({100.0 * (b - a) / a:+.1f}%)")
    print("K2D SIZES: " + f"bits=0 equals K2 at E223/BM16: {'yes' if eq0 else 'NO'}; default {D} equals K2 at E223/BM192 "
          f"(prompt): {'yes' if eqp else 'NO'}; .text K2->K2D: " + "; ".join(rows), flush=True)


if __name__ == "__main__":
    t_switch()
    t_scan()
    t_compile()
    print(f"K2D CPU: {'ALL PASS' if not fails else 'FAILED: ' + ', '.join(fails)}", flush=True)
    sys.exit(1 if fails else 0)
