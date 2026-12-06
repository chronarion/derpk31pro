"""CPU checks of the int8 GEMV's dispatch (w8i.I8W with K31_I8_ROWS) and of the routed output transform's fused
residual add (hook.py K31_I8_ACC), with a stand-in for the k31i8 kernels (no GPU):
  - calls of 1-8 rows take dense_i8 as in 1.3; 9..32 rows one dense_i8_rows launch; 40 rows 32 + 8 (dense_i8_rows
    runs 1-8 rows on dense_i8's kernel); K31_I8_ROWS=8 keeps 1.3's 8-row launches;
  - addto: one acc launch where __call__ would run the GEMV, nothing (False) for a long eager call (the one-GEMM path),
    a float32 or non-contiguous or misshaped y;
  - KimiRoutedOutputTransform.forward as patched: an int8 up-projection with a BF16 residual returns the residual
    with the product added by the epilogue (stand-in) and equals norm -> up -> add_; other cases run the original.
  python3 tests/test_i8_rows_cpu.py      (in the image: torch on CPU; /engine on sys.path)
"""
import os
import sys
import types

os.environ["K31_I8_ROWS"] = os.environ.get("TEST_ROWS", "32")
os.environ.setdefault("K31_I8_ACC", "1")
os.environ.setdefault("K31_SHARED_SIDE", "0")
os.environ.setdefault("K31_DECODE_SPLIT", "0")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import w8i  # noqa: E402

CALLS = []


def _deq(q, s, N, K, spw):
    codes = w8i.unpack(q, N, K, spw).float() - 128.0
    return codes * s[:, None]


class FakeLib:
    """dense_i8 / dense_i8_rows on the CPU: y = bf16(x @ W^T) (acc: y = bf16(y + that)); records each launch."""

    @staticmethod
    def dense_i8(x, q, s, y, y32, ctr, spw):
        assert 1 <= x.shape[0] <= 8
        CALLS.append(("dense_i8", x.shape[0], 0))
        N, K = y.shape[1], x.shape[1]
        y.copy_((x.float() @ _deq(q, s, N, K, spw).T).to(y.dtype))

    @staticmethod
    def dense_i8_rows(x, q, s, y, spw, acc, pdx):
        assert 1 <= x.shape[0] <= 32 and y.dtype == torch.bfloat16 and y.is_contiguous()
        CALLS.append(("dense_i8_rows", x.shape[0], int(acc)))
        N, K = y.shape[1], x.shape[1]
        p = (x.float() @ _deq(q, s, N, K, spw).T).to(torch.bfloat16)
        y.copy_((y.float() + p.float()).to(torch.bfloat16) if acc else p)


def main():
    fails = []
    w8i._LIB["m"] = FakeLib()
    torch.cuda.is_current_stream_capturing = lambda: False      # (no GPU here: eager unless a case says otherwise)
    rows = w8i.ROWS
    g = torch.Generator().manual_seed(0)
    N, K = 256, 128
    iw = w8i.I8W((torch.randn(N, K, generator=g) * 0.02).to(torch.bfloat16))

    def expect(M, want, what):
        CALLS.clear()
        x = torch.randn(M, K, generator=g).to(torch.bfloat16)
        y = iw(x)
        ref = (x.float() @ _deq(iw.q, iw.s, N, K, iw.spw).T).to(torch.bfloat16)
        got = [(n, m) for n, m, _a in CALLS]
        if got != want:
            fails.append(f"{what}: launches {got}, expected {want}")
        if not torch.equal(y, ref):
            fails.append(f"{what}: values differ from the reference")
    skip = w8i.I8W((torch.randn(N, K, generator=g) * 0.02).to(torch.bfloat16))   # K31_I8_ROWS_SKIP per shape
    skip.rows = 8
    CALLS.clear()
    skip(torch.randn(10, K, generator=g).to(torch.bfloat16))
    if [(n, m) for n, m, _a in CALLS] != [("dense_i8", 8), ("dense_i8", 2)]:
        fails.append(f"a weight with rows = 8 (K31_I8_ROWS_SKIP): launches {CALLS}")
    if rows == 32:
        expect(5, [("dense_i8", 5)], "5 rows")
        expect(8, [("dense_i8", 8)], "8 rows")
        expect(10, [("dense_i8_rows", 10)], "10 rows")
        expect(16, [("dense_i8_rows", 16)], "16 rows")
    else:
        expect(5, [("dense_i8", 5)], "5 rows (K31_I8_ROWS=8)")
        expect(10, [("dense_i8", 8), ("dense_i8", 2)], "10 rows (K31_I8_ROWS=8)")
    # 20 and 40 rows inside a "capture" (the GEMV path past K31_I8_BIG_M): patch the capture probe
    cap = torch.cuda.is_current_stream_capturing
    torch.cuda.is_current_stream_capturing = lambda: True
    try:
        if rows == 32:
            expect(20, [("dense_i8_rows", 20)], "20 rows (captured)")
            expect(40, [("dense_i8_rows", 32), ("dense_i8_rows", 8)], "40 rows (captured; 8 rows: the 8-row kernel)")
        else:
            expect(20, [("dense_i8", 8), ("dense_i8", 8), ("dense_i8", 4)], "20 rows (captured, K31_I8_ROWS=8)")
    finally:
        torch.cuda.is_current_stream_capturing = cap
    # addto
    for M, ok_want, what in ((5, True, "5 rows"), (10, True, "10 rows"), (20, False, "20 rows eager (one GEMM)")):
        CALLS.clear()
        x = torch.randn(M, K, generator=g).to(torch.bfloat16)
        y0 = torch.randn(M, N, generator=g).to(torch.bfloat16)
        ya = y0.clone()
        ok = iw.addto(x, ya)
        if ok != ok_want:
            fails.append(f"addto {what}: returned {ok}, expected {ok_want}")
        if ok:
            ref = y0.clone().add_((x.float() @ _deq(iw.q, iw.s, N, K, iw.spw).T).to(torch.bfloat16))
            if not torch.equal(ya, ref):
                fails.append(f"addto {what}: values differ from y0.add_(product)")
            if [a for _n, _m, a in CALLS] != [1] * len(CALLS) or not CALLS:
                fails.append(f"addto {what}: launches {CALLS}")
        elif not torch.equal(ya, y0):
            fails.append(f"addto {what}: changed y although it returned False")
    x = torch.randn(5, K, generator=g).to(torch.bfloat16)
    for y, what in ((torch.zeros(5, N), "float32 y"), (torch.zeros(N, 5, dtype=torch.bfloat16).T, "non-contiguous y"),
                    (torch.zeros(5, N + 64, dtype=torch.bfloat16), "misshaped y")):
        if iw.addto(x, y):
            fails.append(f"addto with {what}: took the fused path")
    # the routed output transform, as hook.py patches it
    from k31_engine import hook
    if hook.I8_ACC:
        class RMS(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.rand(K) + 0.5, requires_grad=False)
                self.variance_epsilon = 1e-6

            def forward(self, h):
                v = h.float().pow(2).mean(-1, keepdim=True)
                return (h.float() * torch.rsqrt(v + self.variance_epsilon)).to(h.dtype) * self.weight.to(h.dtype)

        class Up(torch.nn.Module):
            def __init__(self, iw):
                super().__init__()
                self._k31_i8 = (iw, iw.N)
                self.bias = None

            def forward(self, h):
                return self._k31_i8[0](h), None

        class KimiRoutedOutputTransform(torch.nn.Module):          # vLLM's forward (models/kimi_k3/nvidia)
            def __init__(self, norm, up_proj):
                super().__init__()
                self.norm, self.up_proj = norm, up_proj

            def forward(self, hidden_states, residual=None):
                if self.norm is not None:
                    hidden_states = self.norm(hidden_states)
                hidden_states, _ = self.up_proj(hidden_states)
                if residual is not None:
                    return residual.add_(hidden_states)
                return hidden_states
        mod = types.SimpleNamespace(KimiRoutedOutputTransform=KimiRoutedOutputTransform)
        orig = KimiRoutedOutputTransform.forward
        hook._patch_model(mod)
        if KimiRoutedOutputTransform.forward is orig:
            fails.append("rot: hook._patch_model did not patch KimiRoutedOutputTransform.forward")
        rot = KimiRoutedOutputTransform(RMS(), Up(iw))
        for M in (5, 10):
            h = torch.randn(M, K, generator=g).to(torch.bfloat16)
            res = torch.randn(M, N, generator=g).to(torch.bfloat16)
            ref = orig(rot, h.clone(), res.clone())
            CALLS.clear()
            r2 = res.clone()
            out = rot(h.clone(), r2)
            if out.data_ptr() != r2.data_ptr():
                fails.append(f"rot {M} rows: did not return the residual tensor")
            if not torch.equal(out, ref):
                fails.append(f"rot {M} rows: differs from norm -> up -> add_")
            if not CALLS or any(a != 1 for _n, _m, a in CALLS):
                fails.append(f"rot {M} rows: launches {CALLS} (expected the fused acc launch)")
        h = torch.randn(5, K, generator=g).to(torch.bfloat16)          # no residual: the original path
        if not torch.equal(rot(h.clone()), orig(rot, h.clone())):
            fails.append("rot without residual: differs")
    for f in fails:
        print("  FAIL", f)
    print(f"I8 ROWS CPU TEST (K31_I8_ROWS={rows}): {'PASS' if not fails else 'FAIL'}")
    return not fails


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
