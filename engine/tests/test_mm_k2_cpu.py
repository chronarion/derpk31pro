"""CPU checks of K2 (DerpK31Duo round 8, design 1: trims in the served MegaMoE fork, overlay/megamoe_k31_k2), no GPU:
  0. The switch: both K2 headers without their K2 blocks (the lines from "// K2>> K31_MM_K2" to "// <<K2") are
     overlay/megamoe_k31's byte for byte (v1.4's files); every block is closed and non-empty; a block that ends in
     "#else" (a replacement) is followed, after the replaced lines, by a block that starts with "#endif"; the kernel
     header defaults DRP_K2 to 15, the scheduler header to 0 (any other kernel that includes it); the plain headers
     carry no K2 text.
  1. With nvcc (the image's CUDA 13, sm_103f, the JIT's flags, the served instantiation: 269 rows, top-16, BLOCK_M 16,
     152 SMs): DRP_K2 = 0 compiles to the plain headers' code (the kernel's .text section equal byte for byte), and
     every bit alone and all four compile. Skipped (said so) where nvcc or the include tree is missing.
  2. The walk (bit 4): find_expert's packed reduction and in-chunk scan, modelled lane by lane, give the walk's expert,
     first and end route and pool block offset for every route of random fast-dispatch calls (E 128 / 232 / 269 / 506,
     1-64 rows of 16 picks, rows with no pick).
  3. The claims (bits 1, 2): a discrete-event model of the 76 schedulers (two-stage publish pipeline, up tasks first,
     the L2 claim-order wait, down tasks waiting for their block's up tasks) with clusters that enter late (the shared
     gate/up's overlap): every task is claimed once and run, nothing deadlocks, under the image's fair first wave and
     each K2 variant; then the call's length in the late-entry case (information, not a gate).
  python3 tests/test_mm_k2_cpu.py      (in the image; torch is not needed)"""
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PLAIN = os.path.join(HERE, "..", "overlay", "megamoe_k31", "include", "deep_gemm")
K2INC = os.path.join(HERE, "..", "overlay", "megamoe_k31_k2", "include", "deep_gemm")
IMPLS, SCHED = "impls/sm100_fp8_fp4_mega_moe_situ.cuh", "scheduler/mega_moe.cuh"
BEGIN, END = "// K2>> K31_MM_K2", "// <<K2"
DGI = "/usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include"
NVCC = "/usr/local/cuda/bin/nvcc"
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def strip_k2(text):
    """(the text without its K2 blocks, the blocks' line lists); raises on an unclosed or nested block"""
    out, blocks, cur = [], [], None
    for line in text.splitlines(keepends=True):
        s = line.strip()
        if s == BEGIN:
            assert cur is None, "nested K2 block"
            cur = []
            continue
        if s == END:
            assert cur is not None, "K2 block end without a start"
            blocks.append(cur)
            cur = None
            continue
        (out if cur is None else cur).append(line)
    assert cur is None, "unclosed K2 block"
    return "".join(out), blocks


def t_switch():
    for rel, default in ((IMPLS, 13), (SCHED, 0)):
        ktext, ptext = open(os.path.join(K2INC, rel)).read(), open(os.path.join(PLAIN, rel)).read()
        try:
            text, blocks = strip_k2(ktext)
            ok = text == ptext and blocks and min(len(b) for b in blocks) > 0
        except AssertionError as e:
            ok, blocks = False, [str(e)]
        check(f"{rel}: the K2 build without its K2 blocks = overlay/megamoe_k31's, byte for byte", ok,
              f"({len(blocks)} blocks, {sum(len(b) for b in blocks)} lines)")
        # replacements: a block ending in "#else" opens one, the next block must start with "#endif"; no other block
        # starts with "#endif"; the lines in between hold no preprocessor line that could unbalance the pair
        bad, opened, n_rep, depth = [], False, 0, 0
        for b in blocks:
            body = [x.strip() for x in b if x.strip() and not x.strip().startswith("//")]
            if body and body[0] == "#endif":
                if not opened:
                    bad.append("#endif block without an open replacement")
                opened = False
                n_rep += 1
                body = body[1:]
            elif opened:
                bad.append("a block inside a replacement")
            for x in body:                       # #if / #ifndef / #endif balance inside the block (an #else may end it)
                if x.startswith("#if"):
                    depth += 1
                elif x.startswith("#endif"):
                    depth -= 1
            if body and body[-1] == "#else":
                opened = True
                depth -= 1                       # closed by the #endif block
            if depth != 0:
                bad.append(f"unbalanced block {body[:2]}")
                depth = 0
        m = re.search(r"#ifndef DRP_K2\n#define DRP_K2 (\d+)\n#endif\n#ifndef DRP_K2_FAIR_X\n#define DRP_K2_FAIR_X 5\n#endif", ktext)
        check(f"{rel}: replacements pair up, blocks balance, DRP_K2 defaults to {default}, DRP_K2_FAIR_X to 5",
              not bad and not opened and m is not None and int(m.group(1)) == default,
              f"({n_rep} replacements; {bad[:3]})")
        check(f"{rel}: the plain header has no K2 text", "K2" not in ptext and "DRP_K2" not in ptext)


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


KERNEL_CU = """
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_situ.cuh>
using namespace deep_gemm;
static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_mega_moe_situ_impl<
        5760, 3584, 3072, 269, 0, 16, 16, 128, 128, 8, 8, 128, 128, 69120, 1105920, 11, 3584, 128, 128, 256, 152, 1,
        0x1p+2f, 0x1.9p+4f, true, cutlass::detail::float_e2m1_unpacksmem_t>);
};
"""
FLAGS = ["--cubin", "--gpu-architecture=sm_103f", "-O3", "--compiler-options=-O3",
         "--ptxas-options=--register-usage-level=10", "-std=c++20", "--compiler-options=-fPIC",
         "--compiler-options=-fconcepts", "--expt-relaxed-constexpr", "--expt-extended-lambda",
         "--diag-suppress=39,161,174,177,186,940", "--compiler-options=-Wno-deprecated-declarations,-Wno-abi"]


def t_compile():
    if not (os.path.exists(NVCC) and os.path.isdir(DGI)):
        print(f"SKIP nvcc checks: no {NVCC} or {DGI} here (run in the kimi-k31 image)", flush=True)
        return
    with tempfile.TemporaryDirectory() as d:
        jobs = {}
        for tag, inc, k2 in [("plain", PLAIN, None)] + [(f"k2-{b}", K2INC, b) for b in (0, 1, 2, 4, 8, 13, 15)]:
            root = os.path.join(d, tag)
            shutil.copytree(DGI, os.path.join(root, "inc"))
            for rel in (IMPLS, SCHED):
                shutil.copyfile(os.path.join(inc, rel), os.path.join(root, "inc", "deep_gemm", rel))
            src = os.path.join(root, "kernel.cu")
            open(src, "w").write((f"#define DRP_K2 {k2}\n" if k2 is not None else "") + KERNEL_CU)
            jobs[tag] = (subprocess.Popen([NVCC, src, "--output-file", os.path.join(root, "k.cubin"), *FLAGS,
                                           "--include-path", os.path.join(root, "inc")],
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True), root)
        text = {}
        for tag, (p, root) in jobs.items():
            out, _ = p.communicate(timeout=900)
            ok = p.returncode == 0
            if ok:
                secs = sections(os.path.join(root, "k.cubin"))
                text[tag] = b"".join(v for k, v in sorted(secs.items()) if k.startswith(".text"))
            check(f"nvcc compiles the served instantiation ({tag})", ok,
                  f"({len(text.get(tag, b''))} bytes of code)" if ok else out[-600:])
        if "plain" in text and "k2-0" in text:
            check("DRP_K2 = 0: the kernel's code equals the plain headers' byte for byte", text["plain"] == text["k2-0"],
                  f"({len(text['plain'])} / {len(text['k2-0'])} bytes)")


# ---------------------------------------------------------------- 2. the walk
def walk(counts, token_idx, block_m=16):
    """the kernel's walk from row 0: (expert, first route, end route, pool block offset)"""
    e, start, end, pool = -1, 0, 0, 0
    while token_idx >= end:
        e += 1
        if e >= len(counts):
            return None
        pool += -(-(end - start) // block_m)
        start = end
        end += counts[e]
    return e, start, end, pool


def find_expert(counts, token_idx, block_m=16):
    """find_expert as the K2 header computes it, lane by lane (32 lanes, chunk i holds experts i * 32 + lane)"""
    n_chunks = -(-len(counts) // 32)
    lane_n = [[counts[i * 32 + l] if i * 32 + l < len(counts) else 0 for l in range(32)] for i in range(n_chunks)]
    base, hit_v, hit_base, hit_i, found = 0, None, 0, 0, False
    for i in range(n_chunks):
        v = [(n << 16) | (-(-n // block_m)) for n in lane_n[i]]
        assert all(x < 1 << 32 for x in v)
        total = sum(v) & 0xFFFFFFFF
        here = (not found) and token_idx < ((base + total) & 0xFFFFFFFF) >> 16
        if here:
            hit_v, hit_base, hit_i = v, base, i
        found = found or here
        base = (base + total) & 0xFFFFFFFF
    incl = [sum(hit_v[:l + 1]) & 0xFFFFFFFF for l in range(32)]
    ballot = [token_idx < ((hit_base + incl[l]) & 0xFFFFFFFF) >> 16 for l in range(32)]
    lane = ballot.index(True)
    incl_l, v_l = incl[lane], hit_v[lane]
    end = ((hit_base + incl_l) & 0xFFFFFFFF) >> 16
    return hit_i * 32 + lane, end - (v_l >> 16), end, (hit_base + incl_l - v_l) & 0xFFFF


def t_walk():
    rng = random.Random(7)
    n_calls = n_routes = bad = 0
    for E in (128, 232, 269, 506):
        for _ in range(60):
            T = rng.choice([1, 2, 5, 8, 16, 33, 64])
            counts = [0] * E
            hot = rng.sample(range(E), rng.randint(1, min(E, 40)))
            for _ in range(T):
                if rng.random() < 0.05:
                    continue                              # a row with every pick cut
                for e in rng.sample(range(E), 16) if rng.random() < 0.3 else [rng.choice(hot) for _ in range(16)]:
                    counts[e] += 1
            R = sum(counts)
            n_calls += 1
            for t in range(R):
                n_routes += 1
                if walk(counts, t) != find_expert(counts, t):
                    bad += 1
    check("find_expert (packed reduction + in-chunk scan) = the walk for every route", bad == 0 and n_routes > 0,
          f"({n_calls} calls, {n_routes} routes, {bad} differ)")


# ---------------------------------------------------------------- 3. the claims
def simulate(B, entry, k2, seed, n_clusters=76, l1_per=24, l2_per=14, depth=2, dt=0.05, fair_x=5, late=0, early=False):
    """One call of B pool blocks (one per expert at decode): returns (makespan us, claims per kind ok, problem or None).
    entry[c]: when cluster c's scheduler starts; k2: bits 1 / 2 as in the header; late: DRP_GATE_LATE (the K2D build's), the
    clusters that the fair first wave does not wait for; early: DRP_LEAN's bit 4, a cluster's first up claim made as it
    enters, before it knows the call's tasks (tests/test_mm_gate_cpu.py)."""
    rng = random.Random(seed)
    n1, n2 = B * l1_per, B * l2_per
    total = n1 + n2
    l1_cnt = l2_cnt = 0
    claimed1, claimed2 = [0] * n1, [0] * n2
    done1 = [False] * n1
    left1 = [l1_per] * B
    waves0 = -(-n1 // n_clusters) if n1 else 0
    static = bool(k2 & 2)
    base = n_clusters if static else 0
    fair = not static and not ((k2 & 1) and total >= fair_x * n_clusters)
    S = [dict(waves=waves0, done_l1=False, first=static, published=0, queue=[], running=None, t_end=0.0,
              blocked=None, finished=False) for _ in range(n_clusters)]

    def fair_claimed():
        return min(l1_cnt + (n_clusters if static else 0), n1) + min(l2_cnt, n2)

    def claim(c):
        """the scheduler's get_next_task: ('L1', i) / ('L2', j) / None, or 'wait' (claim-order wait not met)"""
        nonlocal l1_cnt, l2_cnt
        s = S[c]
        if s["blocked"] is not None:                       # an L2 claim waiting for its block's L1 claims
            j = s["blocked"]
            if base + l1_cnt < (j // l2_per + 1) * l1_per:
                return "wait"
            s["blocked"] = None
            return ("L2", j)
        while True:
            if not s["done_l1"] and s["waves"]:
                s["waves"] -= 1
                if s.get("pend") is not None:
                    idx, s["pend"] = s["pend"], None
                elif s["first"]:
                    idx = c
                    s["first"] = False
                else:
                    idx = base + l1_cnt
                    l1_cnt += 1
                if idx >= n1:
                    s["done_l1"] = True
                    continue
                return ("L1", idx)
            j = l2_cnt
            l2_cnt += 1
            if j >= n2:
                return None
            if not s["done_l1"]:
                s["waves"] = 1
            if base + l1_cnt < (j // l2_per + 1) * l1_per:
                s["blocked"] = j
                return "wait"
            return ("L2", j)

    t, steps = 0.0, 0
    finished = 0
    while finished < n_clusters:
        steps += 1
        if steps > 200000:
            return None, False, f"no progress by {t:.0f} us (deadlock): l1 {l1_cnt} l2 {l2_cnt}"
        for c in range(n_clusters):
            s = S[c]
            if t < entry[c] or s["finished"]:
                continue
            if early and "pend" not in s:
                s["pend"] = l1_cnt
                l1_cnt += 1
            # scheduler: publish while a stage is free (depth tasks published and not started)
            while not s["finished"] and len(s["queue"]) < depth and s.get("sentinel") is None:
                if fair and s["published"] == 1 and fair_claimed() < min(n_clusters - late, total):
                    break
                r = claim(c)
                if r == "wait":
                    break
                if r is None:
                    s["sentinel"] = True
                    break
                (claimed1 if r[0] == "L1" else claimed2)[r[1]] += 1
                s["queue"].append(r)
                s["published"] += 1
            # the cluster: finish the running task, start the next one (an L2 task waits for its block's L1 tasks)
            if s["running"] is not None and t >= s["t_end"]:
                kind, i = s["running"]
                if kind == "L1":
                    done1[i] = True
                    left1[i // l1_per] -= 1
                s["running"] = None
            if s["running"] is None and s["queue"]:
                kind, i = s["queue"][0]
                if kind == "L1" or left1[i // l2_per] == 0:
                    s["queue"].pop(0)
                    s["running"] = (kind, i)
                    s["t_end"] = t + (rng.uniform(3.0, 5.0) if kind == "L1" else rng.uniform(2.0, 4.0))
            if s["running"] is None and not s["queue"] and s.get("sentinel"):
                s["finished"] = True
                s["t_fin"] = t
                finished += 1
        t += dt
    ok = all(x == 1 for x in claimed1) and all(x == 1 for x in claimed2) and all(done1)
    return max(s["t_fin"] for s in S), ok, None


def t_claims():
    rng = random.Random(11)
    n, bad = 0, []
    for k2 in (0, 1, 2, 3):
        for B in (0, 1, 2, 3, 4, 7, 16, 25, 40):
            for pattern in ("all", "late", "random"):
                if pattern == "all":
                    entry = [0.0] * 76
                elif pattern == "late":
                    g = rng.choice([6.0, 12.0, 18.0])
                    late = set(rng.sample(range(76), 48))
                    entry = [g + 7.0 if c in late else rng.uniform(0, 1.0) for c in range(76)]
                else:
                    entry = [rng.uniform(0, 25.0) for _ in range(76)]
                span, ok, prob = simulate(B, entry, k2, seed=rng.randint(0, 1 << 30))
                n += 1
                if prob or not ok:
                    bad.append((k2, B, pattern, prob or "claims"))
    check("claims: every task claimed once and run, no deadlock (image's fair wave, K2 bits 1, 2, 1+2; 0-40 blocks; "
          "clusters entering together, 48 late, at random)", not bad, f"({n} calls; {bad[:3]})")
    # information: the call's length with 48 clusters entering G + 7 us late (the gate/up's overlap G), 16 blocks
    for g in (6.0, 12.0, 18.0):
        res = {}
        for k2 in (0, 1, 2):
            spans = []
            for rep in range(6):
                r2 = random.Random(100 + rep)
                late = set(r2.sample(range(76), 48))
                entry = [g + 7.0 if c in late else r2.uniform(0, 1.0) for c in range(76)]
                spans.append(simulate(16, entry, k2, seed=rep)[0])
            res[k2] = sum(spans) / len(spans)
        print(f"INFO late entry G = {g:4.1f} us, 16 blocks: call {res[0]:.1f} us with the fair wave, {res[1]:.1f} with "
              f"K2 bit 1 ({res[1] - res[0]:+.1f}), {res[2]:.1f} with K2 bit 2 ({res[2] - res[0]:+.1f}) [model: task "
              f"times 3-5 / 2-4 us, no HBM sharing]", flush=True)


if __name__ == "__main__":
    t_switch()
    t_walk()
    t_claims()
    t_compile()
    print(f"K2 CPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
    sys.exit(1 if fails else 0)
