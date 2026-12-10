"""K31_EXACT_SRC=store on the GB300: the rows the engine binds at start-up from the record store (exactsrc.StoreRows:
the records read into registered host memory and merged by stager.merge), checked bit for bit, with the rows' scales
as 6-bit codes (K31_SF6=1, every shipped profile) and as int32 words (K31_SF6=0):
  1. against the plain-torch merge of the same records (exactsrc.merged_codes and the lo2 record's exact scale bytes),
     the start-up self-check's own comparison (exactsrc.check_rows) agreeing;
  2. without NATIVE_DIR: the records turned back into the checkpoint's six tensors (exactsrc.checkpoint_tensors, the
     self-check's reference weights) and written by the checkpoint path (hook._write_expert, vLLM's own loader) into
     other rows give the same rows;
  3. with NATIVE_DIR: the six tensors rebuilt from the records equal the official checkpoint's, and the checkpoint's
     experts written by the checkpoint path (what K31_EXACT_SRC=native binds) equal the merged rows (what store binds).
Experts: --per-layer N at random per layer (seeded), or with --rank and --map (a profile's K31_RANK and K31_HBM_MAP;
several maps comma-separated give their union) every expert a profile starts with in GPU memory.
   python3 -I test_exact_src_gpu.py HI2_DIR [--native NATIVE_DIR] [--layers 1-92] [--per-layer 24]
        [--rank RANK.json --map MAP.json[,MAP2.json]] [--formats sf6,int32]
GB300 alone. Prints one line per layer and "EXACT SRC GPU: ALL EQUAL (...)" or "EXACT SRC GPU: DIFFERENT: ..." (exit 1).
"""
import argparse
import json
import os
import random
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "store"))
from k31_engine import exactsrc, recfmt, sf6rows  # noqa: E402
from k31_engine.stager import _row_bytes  # noqa: E402
from build_store import kernel_rows  # noqa: E402

a = argparse.ArgumentParser()
a.add_argument("hi2")
a.add_argument("--native", default="")
a.add_argument("--layers", default="1-92")
a.add_argument("--per-layer", type=int, default=24)
a.add_argument("--rank", default="")
a.add_argument("--map", default="")
a.add_argument("--formats", default="sf6,int32")
a.add_argument("--seed", type=int, default=3)
args = a.parse_args()
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import DeepGemmMegaMoEExperts as M  # noqa: E402
from k31_engine.hook import _write_expert  # noqa: E402

dev = torch.device("cuda")
lay = json.load(open(os.path.join(args.hi2, "layout.json")))
lo_, _, hi_ = args.layers.partition("-")
layers = list(range(int(lo_), int(hi_ or lo_) + 1))
formats = [f for f in args.formats.split(",") if f]
assert set(formats) <= {"sf6", "int32"}, "--formats: sf6 and / or int32"
rng = random.Random(args.seed)
start_set = {}
if args.rank and args.map:
    rank = json.load(open(args.rank))
    rank = rank.get("layers", rank)
    for m in args.map.split(","):
        counts = json.load(open(m))
        counts = counts.get("layers", counts)
        for L in layers:
            start_set[L] = max(start_set.get(L, 0), int(counts.get(str(L), 0)))
    start_set = {L: [int(e) for e in rank[str(L)][:n]] for L, n in start_set.items()}


class Mod:
    """A batch of kernel-layout expert rows as DeepGemmMegaMoEExperts holds them, with vLLM's own loader; six: the
    scales as the 6-bit coded banks the engine binds with K31_SF6=1 (sf6rows)."""

    def __init__(self, n: int, six: bool):
        t = kernel_rows(dev)(n)
        self.w13_weight, self.w2_weight, self.w13_weight_scale, self.w2_weight_scale = t["w13"], t["w2"], t["w13s"], t["w2s"]
        if six:
            banks = tuple(torch.zeros((n, sf6rows.row_bytes(r)), dtype=torch.uint8, device=dev)
                          for r in (self.w13_weight_scale, self.w2_weight_scale))
            object.__setattr__(self, "_k31_sf6", banks)

    @staticmethod
    def _load_weight(dst, src, shard, is_scale):
        M._load_weight(M, dst, src, shard, is_scale)

    def row(self, r: int) -> torch.Tensor:
        """Row r's bytes as the kernel reads them: codes, then the scales as the row holds them."""
        sc = getattr(self, "_k31_sf6", None)
        parts = [_row_bytes(self.w13_weight, r), _row_bytes(self.w2_weight, r)]
        parts += [sc[0][r], sc[1][r]] if sc is not None else [_row_bytes(self.w13_weight_scale, r),
                                                              _row_bytes(self.w2_weight_scale, r)]
        return torch.cat(parts)


B = 16
rows = exactsrc.StoreRows(args.hi2, lay, batch=B)
ck = None
if args.native:
    from k31_engine.ckpt import Experts
    ck = Experts(args.native)
mods = {f: (Mod(B, f == "sf6"), Mod(B, f == "sf6")) for f in formats}
total, bad, t0 = 0, [], time.time()
bytes_store = bytes_native = 0
for L in layers:
    experts = start_set.get(L) if start_set else sorted(rng.sample(range(lay["experts"]), args.per_layer))
    if not experts:
        continue
    lbad = []
    for c0 in range(0, len(experts), B):
        chunk = experts[c0:c0 + B]
        nat = None
        if ck is not None:
            nat = ck.read_layer(L, chunk)                                # views into ck's buffer, valid until the next read
            bytes_native += ck.last_bytes
        for f in formats:
            got, other = mods[f]
            bytes_store += rows.write_rows(L, chunk, got, 0, dev)        # the start-up path; the records stay in rows.hi / .lo
            hi, lo = rows.hi[:len(chunk)].to(dev), rows.lo[:len(chunk)].to(dev)
            for k, e in enumerate(chunk):                                # 1. the plain-torch merge, the self-check's comparison
                codes = exactsrc.merged_codes(hi[k], lo[k], lay)
                g = got.row(k)
                if not torch.equal(g[:codes.numel()], codes):
                    lbad.append((e, f, "codes differ from the plain merge"))
            for r_, e, what in exactsrc.check_rows(got, list(enumerate(chunk)), hi, lo, lay):
                lbad.append((e, f, f"check_rows: {what}"))
            for k, e in enumerate(chunk):
                ct = exactsrc.checkpoint_tensors(hi[k], lo[k], lay)
                if nat is not None:                                      # 3. the checkpoint's own tensors and rows
                    for s in ("w1", "w2", "w3"):
                        for j, part in enumerate(("weight_packed", "weight_scale")):
                            if not torch.equal(ct[s][j], nat[e][s][j].to(dev).view(torch.uint8)):
                                lbad.append((e, f, f"rebuilt {s}.{part} differs from the checkpoint's"))
                    _write_expert(other, k, nat[e], dev)
                else:                                                    # 2. the rebuilt tensors through the loader
                    _write_expert(other, k, ct, dev)
                if not torch.equal(got.row(k), other.row(k)):
                    lbad.append((e, f, "merged row differs from the row the checkpoint path writes"
                                 + (" from the official checkpoint" if nat is not None else " from the rebuilt tensors")))
        total += len(chunk)
    bad += [(L, *x) for x in lbad]
    print(f"layer {L}: {len(experts)} experts{' (the profiles start with these in GPU memory)' if start_set else ''}, "
          f"rows {'/'.join(formats)}: {len(experts) - len({x[0] for x in lbad})}/{len(experts)} equal"
          + (f"; DIFFERENT: {lbad[:4]}" if lbad else ""), flush=True)
rows.close()
if ck is not None:
    ck.close()
dt = time.time() - t0
print(f"read {bytes_store / 1e9:.0f} GB of records and {bytes_native / 1e9:.0f} GB of the checkpoint in {dt:.0f} s")
if bad:
    print(f"EXACT SRC GPU: DIFFERENT: {len(bad)} findings: {bad[:10]}")
    sys.exit(1)
print(f"EXACT SRC GPU: ALL EQUAL ({total} experts over layers {args.layers}, rows {'/'.join(formats)}: the merged rows "
      + ("equal the rows written from the official checkpoint, and the rebuilt tensors equal the checkpoint's"
         if ck is not None else "equal the plain merge and the rows written from the rebuilt checkpoint tensors")
      + ", bit for bit)")
