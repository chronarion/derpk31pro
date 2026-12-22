"""CPU checks of K31_MM_GATE_LATE and K31_MM_LEAN (DRP_GATE_LATE and DRP_LEAN in overlay/megamoe_k31_k2d's headers, made by
overlay/make_k2d.py; docs/mm-decode-trim.md, "The late gate" and "The lean start"), no GPU:
  0. The header: DRP_GATE_LATE is 0 unless the kernel header's copy sets it (k31.sh), its code is there only when it is
     set, in two places (the count of pairs, the gate), and only for the decode instantiations; the arithmetic of the gate as
     written there, over every call size and pair count: it opens at min(pairs - N, tasks) claims, never below, and at N = 0
     as K2's.
  1. The claims (test_mm_k2_cpu.py's model of the 76 schedulers): with 1, 2 or 4 pairs left out of the first wave every task
     is claimed once and run and nothing deadlocks, for 0-10 blocks, with every pair on time, the last one 5-40 us late, more
     pairs late than are left out, and at random.
     The same with every pair's first up claim made as it enters, before it knows the call's tasks (DRP_LEAN's bit 4): claims
     past the call's tasks are dropped, and none is lost.
  2. What the gate is for, in the same model: one pair late by 15 us costs the call about that with the gate as served and
     under 2 us with one pair left out; with every pair on time the two are within 1 us.
  3. DRP_LEAN: 0 by default in both headers, its code only behind it; what bit 1 compiles out is what no code of this
     repository sets (the flags' names appear nowhere outside the overlays).
The compiled code (a prompt instantiation unchanged) is test_mm_k2d_cpu.py's, the mount test_k31sh_mm_k2d.sh's, the bits
and the times on a GPU those of DerpK31Duo's duo/ut_mmgate.sh (the same headers).
  python3 tests/test_mm_gate_cpu.py      (torch is not needed)"""
import os
import random
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_mm_k2_cpu import simulate  # noqa: E402

SCHED = os.path.join(HERE, "..", "overlay", "megamoe_k31_k2d", "include", "deep_gemm", "scheduler", "mega_moe.cuh")
IMPLS = os.path.join(HERE, "..", "overlay", "megamoe_k31_k2d", "include", "deep_gemm", "impls", "sm100_fp8_fp4_mega_moe_situ.cuh")
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def t_header():
    s = open(SCHED).read()
    parts = re.findall(r"^#if DRP_GATE_LATE\n(.*?)^#endif\n", s, re.S | re.M)
    rest = re.sub(r"^#if DRP_GATE_LATE\n(.*?)^#endif\n", "", s, flags=re.S | re.M)
    code = "\n".join(x for x in rest.split("\n") if not x.strip().startswith("//"))
    check("the header: DRP_GATE_LATE 0 by default, its code in two #if blocks and nowhere else",
          "#ifndef DRP_GATE_LATE\n#define DRP_GATE_LATE 0\n#endif\n" in s and len(parts) == 2
          and re.findall(r"gate_late|kGateLate|DRP_GATE_LATE", code) == ["DRP_GATE_LATE"] * 2, f"({len(parts)} blocks)")
    check("the header: the decode instantiations alone (BLOCK_M 16 / 32)",
          "static constexpr uint32_t kGateLate = BLOCK_M <= 32 ? DRP_GATE_LATE : 0;" in parts[0])
    check("the kernel header sets nothing of it", "define DRP_GATE_LATE" not in open(IMPLS).read())
    m = re.search(r"const uint32_t gate_late = target - cute::min\(fair_clusters - kGateLate, target\);\n"
                  r"\s*const auto fair_claimed = \[&\]\(\) \{ return this->fair_claimed\(\) \+ gate_late; \};\n", parts[1])
    loop = s.count("while (fair_claimed() < target) {")
    check("the header: the gate's loop reads the claims through gate_late", m is not None and loop == 1)
    bad = 0
    U = 1 << 32
    for C in (76, 75, 71, 40, 3, 1):                             # pairs that the wave counts (76, fewer with a host lane)
        for total in range(0, 401):
            target = min(C, total)
            for N in range(0, 9):
                late = (target - min((C - N) % U, target)) % U   # (unsigned, as the kernel's)
                opens = next(k for k in range(0, 402) if not (k + late < target))
                want = min(C - N, total) if C > N else (0 if C == N else target)
                bad += opens != want or (N == 0 and late != 0)
    check("the gate opens at min(pairs - N, tasks) claims, at every size", bad == 0, f"({bad} differ)")


def entries(pattern, late_us, rng):
    if pattern == "on time":
        return [rng.uniform(0, 0.5) for _ in range(76)]
    if pattern == "last late":
        e = [rng.uniform(0, 0.5) for _ in range(76)]
        e[rng.randrange(76)] = late_us
        return e
    if pattern == "six late":
        e = [rng.uniform(0, 0.5) for _ in range(76)]
        for c in rng.sample(range(76), 6):
            e[c] = late_us
        return e
    return [rng.uniform(0, 25.0) for _ in range(76)]


def t_claims():
    rng = random.Random(5)
    n, bad = 0, []
    for late, early in ((1, False), (2, False), (4, False), (0, True), (1, True), (4, True)):
        for B in (0, 1, 2, 3, 4, 6, 9, 10):
            for pattern in ("on time", "last late", "six late", "random"):
                e = entries(pattern, rng.choice([5.0, 15.0, 40.0]), rng)
                span, ok, prob = simulate(B, e, 1, seed=rng.randint(0, 1 << 30), dt=0.1, late=late, early=early)
                n += 1
                if prob or not ok:
                    bad.append((late, early, B, pattern, prob or "claims"))
    check("claims: every task claimed once and run, no deadlock (0, 1, 2 and 4 pairs left out, first claims as served or "
          "made at entry; 0-10 blocks; pairs on time, late, at random)", not bad, f"({n} calls; {bad[:3]})")


def t_lean():
    for path in (SCHED, IMPLS):
        s = open(path).read()
        code, on, depth = [], [], 0
        for x in s.split("\n"):                                    # the lines outside every "#if DRP_LEAN..." (its #else part is outside)
            t = x.strip()
            if t.startswith("#if"):
                on.append("DRP_LEAN" in t)
            elif t == "#else" and on:
                on[-1] = False
            elif t.startswith("#endif") and on:
                on.pop()
            elif not any(on) and not t.startswith("//"):
                code.append(x)
        left = [x.strip() for x in code if re.search(r"\bkLean\b|lean_|DRP_LEAN", x)]
        check(f"{os.path.basename(path)}: DRP_LEAN's code only behind it", not left, f"({left[:3]})")
    check("the headers: DRP_LEAN 0 by default (the scheduler's, which the kernel's includes)",
          "#ifndef DRP_LEAN\n#define DRP_LEAN 0\n#endif\n" in open(SCHED).read() and "define DRP_LEAN" not in open(IMPLS).read())
    root, hits = os.path.join(HERE, "..", ".."), []
    for d in ("engine/k31_engine", "engine/hook", "engine/csrc", "sidecar"):
        for r, _, fs in os.walk(os.path.join(root, d)):
            for f in fs:
                if f.endswith((".py", ".cu", ".cc", ".h", ".sh", ".cuh")):
                    t = open(os.path.join(r, f), errors="replace").read()
                    hits += [f"{f}: {w}" for w in ("flag_mode", "skip_combine", "p3fold", "l2_empty_count") if w in t]
    check("nothing in the engine sets what DRP_LEAN's bit 1 compiles out (the R1 flag, the peer fold, the skipped combine)",
          not hits, f"({hits[:3]})")


def t_gain():
    rows = []
    for B in (4, 6, 8):
        v = {}
        for late in (0, 1):
            for D in (0.0, 15.0):
                sp = []
                for rep in range(4):
                    r = random.Random(50 + rep)
                    e = [r.uniform(0, 0.5) for _ in range(76)]
                    e[-1] = D
                    sp.append(simulate(B, e, 1, seed=rep, dt=0.1, late=late)[0])
                v[late, D] = statistics.median(sp)
        rows.append((B, v))
    ok = all(v[0, 15.0] - v[0, 0.0] > 8 and v[1, 15.0] - v[1, 0.0] < 2 and abs(v[1, 0.0] - v[0, 0.0]) < 1 for _, v in rows)
    check("the model: a pair 15 us late, with the gate as served and with one pair left out", ok, "(" + "; ".join(
        f"{B} experts {v[0, 0.0]:.1f} -> {v[0, 15.0]:.1f} us as served, {v[1, 0.0]:.1f} -> {v[1, 15.0]:.1f} with one left out"
        for B, v in rows) + ")")


if __name__ == "__main__":
    t_header()
    t_lean()
    t_claims()
    t_gain()
    print(f"MM GATE CPU: {'ALL PASS' if not fails else 'FAILED: ' + ', '.join(fails)}", flush=True)
    sys.exit(1 if fails else 0)
