"""Timing of the int8 GEMV's multi-row launch (k31i8 dense_i8_rows) against 1.3's 8-row launches, quiet GPU: CUDA
graphs of R calls over enough weight copies to defeat L2 (as bench_i8.py), PDL on as in the engine.

Per engine shape and row count: 8-row launches of dense_i8, one dense_i8_rows launch (ring depth x1, x2), and the
routed output's residual add (dense_i8 + torch add_ against dense_i8_rows acc). Prints us per call; OUT = a JSON file.
  python3 tests/bench_i8_rows.py     (K31_I8_LIB = the k31i8.so, default /engine/band/k31i8.so; ONLY=, ROWS=5,10,15,20)
"""
import importlib.util
import json
import os

os.environ.setdefault("EXL3_I8_PDL", "1")
import torch

dev = torch.device("cuda")
spec = importlib.util.spec_from_file_location("k31i8", os.environ.get("K31_I8_LIB", "/engine/band/k31i8.so"))
k31i8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k31i8)
SHAPES = [(7168, 3584), (3584, 7168), (7168, 12288), (12288, 7168), (2112, 7168), (18432, 1536), (7168, 6144),
          (7168, 14336), (28672, 7168), (7168, 35840), (163840, 7168)]
ONLY = [s for s in os.environ.get("ONLY", "").split(",") if s]
ROWS = [int(r) for r in os.environ.get("ROWS", "5,10,15,20").split(",")]
L2_BYTES = 256 << 20
R = 24


def pack(w):
    W = w.float()
    N, K = W.shape
    spw = 4 if (N // 16) % 4 == 0 else 2 if (N // 16) % 2 == 0 else 1
    s = (W.abs().amax(1) / 127.0).clamp_min(1e-12)
    q = (torch.round(W / s[:, None]) + 128).clamp_(0, 255).to(torch.uint8)
    q = q.view(N // (16 * spw), spw, 2, 8, K // 32, 2, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 8, 2).contiguous().view(-1)
    return q, s.contiguous(), spw


def timed(fn, reps=R, replays=10):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for i in range(3):
            fn(i)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(reps):
            fn(i)
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(replays):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1e3 / (replays * reps)


def main():
    out = {}
    for N, K in SHAPES:
        key = f"{N}x{K}"
        if ONLY and key not in ONLY:
            continue
        C = max(2, -(-2 * L2_BYTES // (N * K)))
        ws = [pack(torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02) for _ in range(C)]
        y32 = torch.zeros(8 * N, dtype=torch.float32, device=dev)
        ctr = torch.zeros(max(1, N // 16), dtype=torch.int32, device=dev)
        torch.cuda.empty_cache()
        for M in ROWS:
            x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
            y = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
            res = torch.randn(M, N, device=dev, dtype=torch.bfloat16)

            def old(i):
                q, s, spw = ws[i % C]
                for r in range(0, M, 8):
                    k31i8.dense_i8(x[r:r + 8], q, s, y[r:r + 8], y32, ctr, spw)

            def new(i, pdx=1):
                q, s, spw = ws[i % C]
                k31i8.dense_i8_rows(x, q, s, y, spw, 0, pdx)

            def old_add(i):
                old(i)
                res.add_(y)

            def new_acc(i):
                q, s, spw = ws[i % C]
                k31i8.dense_i8_rows(x, q, s, res, spw, 1, 1)
            t = {"old": timed(old), "new": timed(new), "new_pdx2": timed(lambda i: new(i, 2)) if M > 8 else None,
                 "old_add": timed(old_add), "new_acc": timed(new_acc)}
            out.setdefault(key, {})[str(M)] = t
            f = lambda v: "   -  " if v is None else f"{v:6.1f}"     # noqa: E731
            print(f"{key:>12} M={M:2d}: 8-row launches {f(t['old'])} us | one launch {f(t['new'])} (x{t['old'] / t['new']:.2f})"
                  f", ring x2 {f(t['new_pdx2'])} | + residual add: {f(t['old_add'])} -> fused {f(t['new_acc'])} us",
                  flush=True)
        del ws
        torch.cuda.empty_cache()
    if os.environ.get("OUT"):
        json.dump(out, open(os.environ["OUT"], "w"), indent=1)


if __name__ == "__main__":
    main()
