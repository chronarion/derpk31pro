"""W option 1 (Fable round 16, 2.2) on the GB300: one k31i8 build's multi-row launch (dense_i8_rows, ring depth x1, PDL
on as in the engine) on the two N = 7,168 shapes at 10 / 16 / 20 rows, timed quiet (CUDA graphs of R calls over
enough weight copies to defeat L2, as bench_i8_rows.py) and in a chain (o_proj 7168x7168 then the routed up 7168x3584,
back to back in one graph, as a layer runs them), and a digest of every output (seeded weights and inputs: two
builds' digests must be equal, bit for bit). One build per process: u16.sh runs it for today's k31i8.so and for the
-DK31_I8_W1 build and compares.
  python3 tests/bench_w1.py   (K31_I8_LIB = the k31i8.so; LABEL; ROWS=10,16,20; OUT = a JSON file)
Prints "W1 <label> <shape> M=<m>: quiet <us> us, blocks <grid>, digest <sha1>" and "W1 <label> chain M=<m>: <us> us".
"""
import hashlib
import importlib.util
import json
import os

os.environ.setdefault("EXL3_I8_PDL", "1")
import torch  # noqa: E402

dev = torch.device("cuda")
spec = importlib.util.spec_from_file_location("k31i8", os.environ.get("K31_I8_LIB", "/engine/band/k31i8.so"))
k31i8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k31i8)
LABEL = os.environ.get("LABEL", "lib")
ROWS = [int(r) for r in os.environ.get("ROWS", "10,16,20").split(",")]
SHAPES = [(7168, 3584), (7168, 7168)]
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


def timed(fn, reps=R, replays=20):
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
    ts = []
    for _ in range(5):                                   # median of 5 timings of `replays` replays
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(replays):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3 / (replays * reps))
    return sorted(ts)[2]


def blocks(N, K, spw):
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    groups = N // (16 * spw)
    cs = max(1, min(8, min((sms * 2 + groups // 2) // groups, K // 32 // 8)))
    return groups * cs


def main():
    out = {"label": LABEL, "lib": os.environ.get("K31_I8_LIB", "/engine/band/k31i8.so"), "cells": {}}
    g = torch.Generator(device=dev).manual_seed(16)
    wsets = {}
    for N, K in SHAPES:
        C = max(2, -(-2 * L2_BYTES // (N * K)))
        wsets[(N, K)] = [pack(torch.randn(N, K, device=dev, dtype=torch.bfloat16, generator=g) * 0.02) for _ in range(C)]
    for M in ROWS:
        xs = {}
        for N, K in SHAPES:
            ws = wsets[(N, K)]
            C = len(ws)
            x = torch.randn(M, K, device=dev, dtype=torch.bfloat16, generator=g)
            y = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
            xs[(N, K)] = (x, y)
            q, s, spw = ws[0]
            k31i8.dense_i8_rows(x, q, s, y, spw, 0, 1)
            torch.cuda.synchronize()
            dig = hashlib.sha1(y.view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:16]

            def one(i, x=x, y=y, ws=ws, C=C):
                q, s, spw = ws[i % C]
                k31i8.dense_i8_rows(x, q, s, y, spw, 0, 1)
            t = timed(one)
            key = f"{N}x{K}"
            out["cells"].setdefault(key, {})[str(M)] = {"quiet_us": t, "digest": dig, "blocks": blocks(N, K, spw)}
            print(f"W1 {LABEL} {key} M={M:2d}: quiet {t:6.2f} us, blocks {blocks(N, K, spw)}, digest {dig}", flush=True)
        (xo, yo), (xu, yu) = xs[(7168, 7168)], xs[(7168, 3584)]
        wo, wu = wsets[(7168, 7168)], wsets[(7168, 3584)]

        def chain(i):
            q, s, spw = wo[i % len(wo)]
            k31i8.dense_i8_rows(xo, q, s, yo, spw, 0, 1)
            q, s, spw = wu[i % len(wu)]
            k31i8.dense_i8_rows(xu, q, s, yu, spw, 0, 1)
        tc = timed(chain)
        out["cells"].setdefault("chain", {})[str(M)] = {"us": tc}
        print(f"W1 {LABEL} chain M={M:2d}: o_proj + up back to back {tc:6.2f} us", flush=True)
    if os.environ.get("OUT"):
        json.dump(out, open(os.environ["OUT"], "w"), indent=1)
    print("W1 BENCH DONE", flush=True)


if __name__ == "__main__":
    main()
