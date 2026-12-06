"""The int8 GEMV's multi-row launch (k31i8 dense_i8_rows, K31_I8_ROWS) against 1.3's 8-row launches, bit for bit.

Every engine shape (N x K) at 1..32 and 40 rows, BF16 x and y:
  - dense_i8_rows (one launch, tiles of 8 rows; ring depth x1 and x2) == dense_i8 in launches of 8 rows (this build),
  - acc = 1: y0 + the product, == y0.add_(dense_i8's product) (the routed output's residual add, K31_I8_ACC),
  - inside a CUDA graph, with the kernels' programmatic dependent launch on (EXL3_I8_PDL=1), replayed,
  - w8i.I8W (the engine's wrapper) with K31_I8_ROWS=32: __call__ and addto against the same references.
With REF_OUT / REF_IN, the 8-row results also cross the process boundary: REF_OUT=f writes a digest of every 8-row
output (run it with K31_I8_LIB = 1.3's k31i8.so), REF_IN=f checks this build's 8-row outputs against them, so the
reference is 1.3's own kernel and not only this build's dense_i8.
  python3 tests/test_i8_rows.py          (GPU; K31_I8_LIB = the k31i8.so to test, default /engine/band/k31i8.so)
  ONLY=7168x3584,... ROWS=5,10,20 to narrow it.
"""
import hashlib
import importlib.util
import json
import os
import sys

os.environ.setdefault("EXL3_I8_PDL", "1")
os.environ.setdefault("K31_I8_ROWS", "32")
import torch

dev = torch.device("cuda")
LIB = os.environ.get("K31_I8_LIB", "/engine/band/k31i8.so")
spec = importlib.util.spec_from_file_location("k31i8", LIB)
k31i8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k31i8)
SHAPES = [(7168, 3584), (3584, 7168), (7168, 12288), (12288, 7168), (2112, 7168), (18432, 1536), (7168, 6144),
          (7168, 14336), (28672, 7168), (7168, 35840), (163840, 7168)]
ONLY = [s for s in os.environ.get("ONLY", "").split(",") if s]
ROWS = [int(r) for r in os.environ.get("ROWS", ",".join(str(m) for m in list(range(1, 33)) + [40])).split(",")]
HAS_ROWS = hasattr(k31i8, "dense_i8_rows")


def rows_call(x, q, s, y, spw, acc, pdx):
    """dense_i8_rows as w8i dispatches it: launches of at most 32 rows (the kernel takes 1..32)"""
    for r in range(0, x.shape[0], 32):
        k31i8.dense_i8_rows(x[r:r + 32], q, s, y[r:r + 32], spw, acc, pdx)


def pack(w):
    """w8i.quantize's packing (absmax scales: the packing, not the clip choice, is what the kernels see)."""
    W = w.float()
    N, K = W.shape
    spw = 4 if (N // 16) % 4 == 0 else 2 if (N // 16) % 2 == 0 else 1
    s = (W.abs().amax(1) / 127.0).clamp_min(1e-12)
    q = (torch.round(W / s[:, None]) + 128).clamp_(0, 255).to(torch.uint8)
    q = q.view(N // (16 * spw), spw, 2, 8, K // 32, 2, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 8, 2).contiguous().view(-1)
    return q, s.contiguous(), spw


def ref8(x, q, s, spw, N):
    """1.3's call pattern: dense_i8 in launches of 8 rows."""
    M = x.shape[0]
    y = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
    y32 = torch.zeros(8 * N, dtype=torch.float32, device=dev)
    ctr = torch.zeros(max(1, N // 16), dtype=torch.int32, device=dev)
    for r in range(0, M, 8):
        k31i8.dense_i8(x[r:r + 8], q, s, y[r:r + 8], y32, ctr, spw)
    return y


def digest(t):
    return hashlib.sha256(t.view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:16]


def main():
    ref_out = os.environ.get("REF_OUT")
    ref_in = json.load(open(os.environ["REF_IN"])) if os.environ.get("REF_IN") else None
    digests, fails, checks = {}, [], 0
    # one generator per (shape, rows, use): the inputs do not depend on what else ran (the reference build, without
    # dense_i8_rows, skips the graph checks; a shared generator would hand every later shape other weights)
    def gen(*key):
        seed = 0
        for k in key:
            seed = seed * 1000003 + k
        return torch.Generator(device="cpu").manual_seed(seed & 0x7FFFFFFFFFFF)
    for si, (N, K) in enumerate(SHAPES):
        key = f"{N}x{K}"
        if ONLY and key not in ONLY:
            continue
        w = (torch.randn(N, K, generator=gen(1234, si)) * 0.02).to(dev, torch.bfloat16)
        q, s, spw = pack(w)
        del w
        for M in ROWS:
            g = gen(1234, si, M)
            x = (torch.randn(M, K, generator=g) * 1.5).to(dev, torch.bfloat16)
            y0 = (torch.randn(M, N, generator=g) * 0.5).to(dev, torch.bfloat16)
            ref = ref8(x, q, s, spw, N)
            torch.cuda.synchronize()
            d = digest(ref)
            digests[f"{key}/{M}"] = d
            if ref_in is not None:
                checks += 1
                if ref_in.get(f"{key}/{M}") != d:
                    fails.append(f"{key} M={M}: 8-row launches differ from the reference build's")
            if ref_out or not HAS_ROWS:
                continue
            for pdx in (1, 2):
                y = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
                rows_call(x, q, s, y, spw, 0, pdx)
                ya = y0.clone()
                rows_call(x, q, s, ya, spw, 1, pdx)
                torch.cuda.synchronize()
                checks += 2
                if not torch.equal(y, ref):
                    n_bad = int((y != ref).sum())
                    fails.append(f"{key} M={M} pdx={pdx}: {n_bad} of {y.numel()} values differ from 8-row launches")
                if not torch.equal(ya, y0.clone().add_(ref)):
                    fails.append(f"{key} M={M} pdx={pdx}: acc differs from y0.add_(product)")
        if not ref_out and HAS_ROWS:                     # CUDA graph with PDL, at three row counts
            for M in (5, 10, 20):
                if M not in ROWS:
                    continue
                g = gen(4321, si, M)
                x = (torch.randn(M, K, generator=g) * 1.5).to(dev, torch.bfloat16)
                y0 = (torch.randn(M, N, generator=g) * 0.5).to(dev, torch.bfloat16)
                ref = ref8(x, q, s, spw, N)
                y = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
                ya = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
                st = torch.cuda.Stream()
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    ya.copy_(y0)
                    k31i8.dense_i8_rows(x, q, s, y, spw, 0, 1)
                    k31i8.dense_i8_rows(x, q, s, ya, spw, 1, 1)
                torch.cuda.current_stream().wait_stream(st)
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    ya.copy_(y0)
                    k31i8.dense_i8_rows(x, q, s, y, spw, 0, 1)
                    k31i8.dense_i8_rows(x, q, s, ya, spw, 1, 1)
                for _ in range(3):
                    y.zero_()
                    gr.replay()
                torch.cuda.synchronize()
                checks += 2
                if not torch.equal(y, ref) or not torch.equal(ya, y0.clone().add_(ref)):
                    fails.append(f"{key} M={M}: differs in a CUDA graph replay")
        print(f"{key}: {'ok' if not any(f.startswith(key + ' ') for f in fails) else 'FAIL'}", flush=True)
        del q, s
        torch.cuda.empty_cache()
    if ref_out:
        json.dump(digests, open(ref_out, "w"), indent=0)
        print(f"wrote {len(digests)} digests of 8-row outputs to {ref_out}")
        return True
    if HAS_ROWS:                                         # the engine's wrapper
        sys.path.insert(0, "/engine")
        os.environ["K31_I8_LIB"] = LIB
        from k31_engine import w8i
        assert w8i.ROWS == 32, w8i.ROWS
        g2 = torch.Generator(device="cpu").manual_seed(99)
        for N, K in [(7168, 3584), (7168, 12288)]:
            w = (torch.randn(N, K, generator=g2) * 0.02).to(dev, torch.bfloat16)
            iw = w8i.I8W(w)
            for M in (5, 10, 16, 20, 40):
                x = (torch.randn(M, K, generator=g2) * 1.5).to(dev, torch.bfloat16)
                y0 = (torch.randn(M, N, generator=g2) * 0.5).to(dev, torch.bfloat16)
                ref = ref8(x, iw.q, iw.s, iw.spw, N)
                k31i8.dense_i8_rows(x[:min(M, 32)], iw.q, iw.s, torch.empty(min(M, 32), N, dtype=torch.bfloat16,
                                    device=dev), iw.spw, 1, 1)   # (the kernels loaded before the capture)
                torch.cuda.synchronize()
                st = torch.cuda.Stream()                 # (capturing: the GEMV path at any row count)
                with torch.cuda.stream(st):
                    gr = torch.cuda.CUDAGraph()
                    yc = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
                    ya = y0.clone()
                    with torch.cuda.graph(gr, stream=st):
                        iw(x, yc)
                        ok_acc = iw.addto(x, ya)
                    gr.replay()
                torch.cuda.synchronize()
                checks += 2
                if not torch.equal(yc, ref):
                    fails.append(f"w8i.I8W {N}x{K} M={M}: __call__ differs")
                if not ok_acc or not torch.equal(ya, y0.clone().add_(ref)):
                    fails.append(f"w8i.I8W {N}x{K} M={M}: addto differs (took the fused path: {ok_acc})")
            del iw, w
        print("w8i.I8W: ok" if not any(f.startswith("w8i") for f in fails) else "w8i.I8W: FAIL", flush=True)
    for f in fails[:40]:
        print("  FAIL", f)
    print(f"I8 ROWS TEST: {'PASS' if not fails else 'FAIL'} ({checks} checks, {len(fails)} failures; "
          f"dense_i8_rows {'present' if HAS_ROWS else 'MISSING'})")
    return not fails and HAS_ROWS


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
