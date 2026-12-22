"""K31_MERGE_FAST on one GPU (docs/decode-kernels.md): merge_fast_kernel against merge_kernel on random records of the served
shape, plain and 6-bit scale rows: the same bytes; the times.
  python3 tests/test_merge_fast.py            (a minute, most of it the compiler; "MERGE FAST: ALL PASS")"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import stager2 as S  # noqa: E402

dev = torch.device("cuda:0")
g = torch.Generator(device=dev).manual_seed(3)
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


N13, N2, KQ13, KQ2 = 6144, 3584, 28, 24
C13, C2 = N13 * KQ13 * 128 // 4, N2 * KQ2 * 128 // 4
S13, S2 = N13 * KQ13 * 4, N2 * KQ2 * 4
geo = lambda six: [0, six, N13, N2, KQ13, KQ2, C13 // S.CHUNK, C2 // S.CHUNK, S13 // S.CHUNK, S2 // S.CHUNK, S.CHUNK,   # noqa: E731
                   S.CHUNK]
m = S._module()
rec = lambda: torch.randint(0, 256, (C13 + C2 + S13 + S2,), dtype=torch.uint8, device=dev, generator=g)    # noqa: E731


class Row:
    def __init__(self):
        self.t = [torch.full((n + 64,), 0xA5, dtype=torch.uint8, device=dev) for n in (2 * C13, 2 * C2, S13, S2)]

    def bases(self):
        return [x.data_ptr() for x in self.t]


for six in (0, 1):
    for blocks in (152, 64, 1):
        hi, lo = rec(), rec()
        a, b = Row(), Row()
        m.merge(hi.data_ptr(), lo.data_ptr(), a.bases(), geo(six), blocks)
        m.merge_fast(hi.data_ptr(), lo.data_ptr(), b.bases(), geo(six), blocks)
        check(f"the same bytes, {'6-bit' if six else 'plain'} scales, {blocks} blocks",
              all(torch.equal(x, y) for x, y in zip(a.t, b.t)) and not torch.equal(a.t[0][:4096], hi[:4096]))
hi, lo, rows = [rec() for _ in range(4)], [rec() for _ in range(4)], [Row() for _ in range(4)]


def us(f, n=40):
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for i in range(8):
        f(hi[i % 4].data_ptr(), lo[i % 4].data_ptr(), rows[i % 4].bases(), geo(1), BLOCKS)
    torch.cuda.synchronize()
    e0.record()
    for i in range(n):
        f(hi[i % 4].data_ptr(), lo[i % 4].data_ptr(), rows[i % 4].bases(), geo(1), BLOCKS)
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1e3 / n


for BLOCKS in (152, 304, 608):
    t = [min(us(m.merge), us(m.merge)), min(us(m.merge_fast), us(m.merge_fast))]
    print(f"one merge, {BLOCKS} blocks: {t[0]:.1f} us, the fast one {t[1]:.1f}", flush=True)
print("MERGE FAST: " + ("ALL PASS" if not fails else f"FAILED: {', '.join(fails)}"), flush=True)
