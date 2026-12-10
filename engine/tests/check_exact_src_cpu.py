"""K31_EXACT_SRC=store, its premise checked on CPU: the record store's hi2 + lo2 records of an expert, merged as the
promotion merge does it (stager.merge), give exactly the kernel-layout rows vLLM's own loader writes from the official
checkpoint: the MXFP4 code bytes of w13 and w2 and their UE8M0 scale bytes, bit for bit. No GPU: the rows come from
vLLM's `DeepGemmMegaMoEExperts._load_weight` on CPU tensors (as tests/test_merge.py builds them on the GPU), the
merge from its plain-torch transcription (exactsrc.merged_codes; the record format: store/build_store.py,
k31_engine/recfmt.py). Also checked: the checkpoint's six tensors rebuilt from the two records
(exactsrc.checkpoint_tensors, the start-up self-check's reference weights without the checkpoint) equal the
checkpoint's own, and the hi2 record's scales are the lo2 record's lowered by one (zero stays zero), through recfmt's
decoder.

   python3 -I check_exact_src_cpu.py HI2_DIR NATIVE_DIR [--layers 1,2,30,46,61,92] [--per-layer 48]
      [--rank RANK.json --map HBM_MAP.json] [--seed 1] [--experts L:e,e,...;L:e,...]

Experts: per layer `--per-layer` drawn at random (seeded) plus, with `--rank` and `--map` (a profile's K31_RANK and
K31_HBM_MAP: the first map[L] experts of the layer's ranking are resident), the same number from each side of the
resident cut, so the sample holds experts the server keeps in GPU memory from the start (bound from these records with
K31_EXACT_SRC=store) and experts it only stages from their hi2 record until a promotion merges them; `--experts` adds
named ones (e.g. records with scale exceptions). Prints one line per layer and a verdict line
"EXACT SRC CPU: ALL EQUAL (n experts, ...)" or "EXACT SRC CPU: DIFFERENT: ..." (exit 1)."""
import argparse
import json
import os
import random
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "store"))
from k31_engine import exactsrc, recfmt  # noqa: E402
from k31_engine.ckpt import Experts  # noqa: E402
from build_store import flat, kernel_rows  # noqa: E402

a = argparse.ArgumentParser()
a.add_argument("hi2"); a.add_argument("native")
a.add_argument("--layers", default="1,2,30,46,61,92")
a.add_argument("--per-layer", type=int, default=48)
a.add_argument("--map", default="")
a.add_argument("--rank", default="")
a.add_argument("--seed", type=int, default=1)
a.add_argument("--experts", default="")
args = a.parse_args()
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import DeepGemmMegaMoEExperts as M  # noqa: E402

lay = json.load(open(os.path.join(args.hi2, "layout.json")))
R, RL = lay["record_bytes"], recfmt.lo2_bytes(lay)
nb = lay["native_bytes"]
CODES = lay["codes_bytes"]
SF = nb["w13s"] + nb["w2s"]
assert CODES * 2 == nb["w13"] + nb["w2"] and RL == CODES + SF, "unexpected record layout"
layers = [int(x) for x in args.layers.split(",") if x]
named = {}
for part in [p for p in args.experts.split(";") if p]:
    L, es = part.split(":")
    named.setdefault(int(L), []).extend(int(e) for e in es.split(","))
resident = {}
if args.map and args.rank:
    counts = json.load(open(args.map))
    counts = counts.get("layers", counts)
    rank = json.load(open(args.rank))
    rank = rank.get("layers", rank)
    for L in layers:
        if str(L) in counts and str(L) in rank:
            resident[L] = set(int(e) for e in rank[str(L)][:int(counts[str(L)])])
rng = random.Random(args.seed)


def merge_ref(hi: torch.Tensor, lo: torch.Tensor):
    """hi2 + lo2 records -> (code bytes w13 then w2 in memory order, exact scale bytes w13s then w2s), with the merge
    k31_engine/exactsrc.py uses for its checks (the engine's own merge is stager.merge on the GPU)."""
    return exactsrc.merged_codes(hi, lo, lay), lo[CODES:CODES + SF]


def pread(path, off, n):
    buf = bytearray(n)
    fd = os.open(path, os.O_RDONLY)
    try:
        got = os.preadv(fd, [memoryview(buf)], off)
    finally:
        os.close(fd)
    assert got == n, f"{path}: short read at {off}"
    return torch.frombuffer(buf, dtype=torch.uint8)


ck = Experts(args.native, workers=2, buf_bytes=512 << 20)
ck.buf = torch.empty(ck.buf_bytes, dtype=torch.uint8)          # ckpt pins its staging buffer; no GPU here
mk = kernel_rows(torch.device("cpu"))
total, bad, t0, nbytes = 0, [], time.time(), 0
kinds = {"resident": 0, "staged": 0, "unlabelled": 0}
for L in layers:
    pick = set(named.get(L, []))
    pick |= set(rng.sample(range(lay["experts"]), args.per_layer))
    if L in resident:
        res, rest = sorted(resident[L]), sorted(set(range(lay["experts"])) - resident[L])
        pick |= set(rng.sample(res, min(args.per_layer, len(res)))) | set(rng.sample(rest, min(args.per_layer, len(rest))))
    experts = sorted(pick)
    lbad, scale_mism, ckpt_bad = [], 0, 0
    for b0 in range(0, len(experts), 16):
        batch = experts[b0:b0 + 16]
        t = ck.read_layer(L, batch)
        nbytes += ck.last_bytes
        want = mk(len(batch))
        for r, e in enumerate(batch):
            for shard in ("w1", "w2", "w3"):
                p, s = t[e][shard]
                pre = "w2" if shard == "w2" else "w13"
                M._load_weight(M, want[pre][r], p.clone(), shard, False)
                M._load_weight(M, want[pre + "s"][r], s.clone(), shard, True)
        for r, e in enumerate(batch):
            hi = pread(os.path.join(args.hi2, f"L{L:02d}.hi2"), e * R, R)
            lo = pread(os.path.join(args.hi2, f"L{L:02d}.lo2"), e * RL, RL)
            nbytes += R + RL
            codes, sf = merge_ref(hi, lo)
            ct = exactsrc.checkpoint_tensors(hi, lo, lay)
            if not all(torch.equal(ct[sh][j], t[e][sh][j].view(torch.uint8)) for sh in ("w1", "w2", "w3") for j in (0, 1)):
                ckpt_bad += 1
                bad.append((L, e, ["checkpoint tensors"]))
            w = [flat(want[k][r:r + 1])[0] for k in ("w13", "w2", "w13s", "w2s")]
            ok = (torch.equal(codes[:nb["w13"]], w[0]) and torch.equal(codes[nb["w13"]:], w[1])
                  and torch.equal(sf[:nb["w13s"]], w[2]) and torch.equal(sf[nb["w13s"]:], w[3]))
            # the hi2 record's own scales: the lo2 record's lowered by one, zero kept (format check, not the merge)
            k1 = recfmt.k2_to_k1(hi.view(1, -1), lay)[0] if recfmt.fmt(lay) == recfmt.K2 else hi
            hs = k1[CODES:CODES + SF].to(torch.int16)
            lowered = torch.clamp(sf.to(torch.int16) - 1, min=0)
            if not torch.equal(hs, lowered):
                scale_mism += 1
            kind = ("resident" if e in resident[L] else "staged") if L in resident else "unlabelled"
            kinds[kind] += 1
            total += 1
            if not ok:
                diff = [k for k, x, y in zip(("w13", "w2", "w13s", "w2s"), (codes[:nb["w13"]], codes[nb["w13"]:],
                        sf[:nb["w13s"]], sf[nb["w13s"]:]), w) if not torch.equal(x, y)]
                lbad.append((e, diff))
    bad += [(L, e, d) for e, d in lbad]
    print(f"layer {L}: {len(experts)} experts ({sum(1 for e in experts if L in resident and e in resident[L])} in the "
          f"GPU-memory map), merged rows equal to vLLM's rows from the checkpoint: {len(experts) - len(lbad)}/"
          f"{len(experts)}; the checkpoint's tensors rebuilt from the records equal its own: {len(experts) - ckpt_bad}/"
          f"{len(experts)}; hi2 scales = lo2 scales lowered by one: {len(experts) - scale_mism}/{len(experts)}"
          + (f"; DIFFERENT: {lbad[:5]}" if lbad else ""), flush=True)
dt = time.time() - t0
print(f"read {nbytes / 1e9:.1f} GB in {dt:.0f} s; experts by kind: {kinds}")
if bad:
    print(f"EXACT SRC CPU: DIFFERENT: {len(bad)} of {total} experts: {bad[:10]}")
    sys.exit(1)
print(f"EXACT SRC CPU: ALL EQUAL ({total} experts over layers {args.layers}: code bytes and scale bytes of w13 and w2, "
      f"and the checkpoint's six tensors rebuilt from the records, bit for bit)")
