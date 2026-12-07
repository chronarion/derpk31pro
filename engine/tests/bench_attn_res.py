"""Design E (1.5): AttnRes for decode rows on one program per row (vLLM's Triton kernel, ops/attn_res.py, which vLLM
uses only where its native op does not apply) against the native op (torch.ops._C.kimi_k3_attn_res, 152 blocks), at
the shapes of K3.1's layers: hidden 7,168, 8 stored blocks (block size 12 over 93 layers), 1-8 of them plus the prefix
as sources (2-9), with the prefix update (delta), with or without the block write, the output RMSNorm on.

Per case and row count (ROWS, default 5,1,10): us per call in CUDA graphs of R calls over 8 input sets (quiet GPU;
the inputs are 0.6 MB at 5 rows, so where they sit hardly matters), and the outputs against the native op's: largest
difference in units of the BF16 output's last place, floored at the row's scale (ulp_diff: the unit at max(|a|, the
row's RMS x 2^-6); the unfloored largest is printed too, for information), share of outputs that differ, and the
prefix update and block write bit for bit. The Triton launch is vLLM's own fallback
(source tiles of 4 and 8 warps below 256 rows), plus NW=4 (4 warps) for comparison.
  python3 tests/bench_attn_res.py      (in the vLLM image on the GB300; OUT = a JSON file)
"""
import importlib
import json
import os

import torch

from vllm import _custom_ops as ops

ar = importlib.import_module("vllm.models.kimi_k3.nvidia.ops.attn_res")
dev = torch.device("cuda")
H, B = 7168, 8
ROWS = [int(r) for r in os.environ.get("ROWS", "5,1,10").split(",")]
R, REPLAYS, COPIES = 48, 30, 8
EPS = 1e-5


def triton_call(prefix, delta, blocks, nw, qk, onw, num_blocks, write_idx, num_warps=None, block_l=None):
    """vLLM's fallback launch (attn_res.attn_res below its native branch), with optional overrides."""
    T = prefix.shape[0]
    out = prefix.new_empty(prefix.shape)
    if block_l is None:
        block_l, num_warps = (1, 4) if (T >= 256 or num_blocks <= 1) else (4, 8)
    ar._attn_res_kernel[(T,)](
        prefix, delta, blocks, nw, qk, onw, out,
        prefix.stride(0), 0 if delta is None else delta.stride(0), blocks.stride(0), blocks.stride(1), out.stride(0),
        num_blocks, H, write_idx, EPS, EPS,
        HAS_DELTA=delta is not None, WRITE_BLOCK=write_idx >= 0, APPLY_OUTPUT_NORM=onw is not None,
        BLOCK_L=block_l, BLOCK_D=ar.triton.next_power_of_2(H), num_warps=num_warps, num_stages=2,
        launch_pdl=ar.current_platform.is_arch_support_pdl())
    return out


def native_call(prefix, delta, blocks, nw, qk, onw, num_blocks, write_idx):
    return ops.kimi_k3_attn_res(prefix, delta, blocks, nw, qk, onw, num_blocks, write_idx, EPS, EPS)


def inputs(T, g):
    prefix = (torch.randn(T, H, generator=g) * 4).bfloat16()
    delta = torch.randn(T, H, generator=g).bfloat16()
    blocks = (torch.randn(T, B, H, generator=g) * torch.linspace(1, 6, B)[None, :, None]).bfloat16()
    nw = (1 + 0.1 * torch.randn(H, generator=g)).bfloat16()
    qk = (0.05 * torch.randn(H, generator=g)).bfloat16()
    onw = (1 + 0.1 * torch.randn(H, generator=g)).bfloat16()
    return [t.to(dev) for t in (prefix, delta, blocks, nw, qk, onw)]


FLOOR = 2.0 ** -6          # the ulp's floor: an output below the row's RMS x FLOOR counts as that size


def ulp_diff(a, b):
    """Largest |a - b| in units of the BF16 last place at |a|, floored at the row's scale (the unit at max(|a|, the
    row's RMS x 2^-6)): the Triton and native sum orders and the native op's approximate exp2 put outputs that nearly
    cancel (2e-8 .. 9e-6 x their row's RMS) hundreds or thousands of units apart at their own size, without either
    being less accurate for the row (review 18:20). Returns (floored max, unfloored max, share of elements that
    differ)."""
    af, bf = a.float(), b.float()
    ne = (a.view(torch.int16) != b.view(torch.int16))
    rms = af.pow(2).mean(-1, keepdim=True).sqrt()

    def worst(mag):
        e = torch.floor(torch.log2(mag.clamp_min(1e-30)))
        return float(((af - bf).abs() / torch.exp2(e - 7)).max())
    return worst(torch.maximum(af.abs(), rms * FLOOR)), worst(af.abs()), float(ne.float().mean())


def timed(fn, sets):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for i in range(3):
            fn(sets[i % len(sets)])
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(R):
            fn(sets[i % len(sets)])
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(REPLAYS):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1e3 / (REPLAYS * R)


def main():
    torch.zeros(1, device=dev)
    print("device", torch.cuda.get_device_name(0), "| native op:", hasattr(torch.ops._C, "kimi_k3_attn_res"),
          flush=True)
    g = torch.Generator().manual_seed(5)
    cases = []          # (name, num_blocks, with delta, write index)
    for k in range(1, B + 1):
        cases.append((f"{k + 1} sources", k, True, -1))
    for k in (1, 4, 7):
        cases.append((f"{k + 1} sources, block write {k}", k, True, k))
    for k in (2, 8):
        cases.append((f"{k + 1} sources, no delta", k, False, -1))
    res = []
    for T in ROWS:
        for name, k, with_delta, widx in cases:
            sets = [inputs(T, g) for _ in range(COPIES)]
            # outputs: native and Triton from the same fresh inputs (both update the prefix / write a block in place)
            p, d, b, nw, qk, onw = sets[0]
            pa, ba, pb, bb = p.clone(), b.clone(), p.clone(), b.clone()
            ya = native_call(pa, d if with_delta else None, ba, nw, qk, onw, k, widx)
            yb = triton_call(pb, d if with_delta else None, bb, nw, qk, onw, k, widx)
            torch.cuda.synchronize()
            ulp, ulp_raw, share = ulp_diff(ya, yb)
            same_prefix = bool(torch.equal(pa.view(torch.int16), pb.view(torch.int16)))
            same_blocks = bool(torch.equal(ba.view(torch.int16), bb.view(torch.int16)))
            # times: the prefix grows by delta on every call (in place); fine for timing
            tn = timed(lambda s: native_call(s[0], s[1] if with_delta else None, s[2], s[3], s[4], s[5], k, widx), sets)
            tt = timed(lambda s: triton_call(s[0], s[1] if with_delta else None, s[2], s[3], s[4], s[5], k, widx), sets)
            tt4 = timed(lambda s: triton_call(s[0], s[1] if with_delta else None, s[2], s[3], s[4], s[5], k, widx,
                                              num_warps=4, block_l=4 if k > 1 else 1), sets)
            r = {"rows": T, "case": name, "native_us": round(tn, 2), "triton_us": round(tt, 2),
                 "triton_nw4_us": round(tt4, 2), "max_ulp": round(ulp, 2), "max_ulp_unfloored": round(ulp_raw, 2),
                 "share_differ": round(share, 4),
                 "prefix_same": same_prefix, "blocks_same": same_blocks}
            res.append(r)
            print(f"ATTNRES T={T} {name:32s} native {tn:6.2f} us | triton {tt:6.2f} us (4 warps {tt4:6.2f}) | "
                  f"outputs: max {ulp:.1f} ulp at the row's scale (unfloored {ulp_raw:.1f}), {100 * share:.2f}% differ | "
                  f"prefix {'same' if same_prefix else 'DIFF'}"
                  f" | blocks {'same' if same_blocks else 'DIFF'}", flush=True)
    if os.environ.get("OUT"):
        json.dump(res, open(os.environ["OUT"], "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
