"""exactsrc on the CPU, without the record store, the checkpoint or a GPU: experts of random bytes are laid out by
vLLM's own loader (DeepGemmMegaMoEExperts._load_weight, as store/build_store.py lays them out), split into a hi2 and
a lo2 record as the store build splits them (build_store.pairs, the lo2 record's exact scale bytes), and put back
together: exactsrc.merged_codes must give the loader's code bytes and exactsrc.checkpoint_tensors the six tensors
that went in, bit for bit, for records of either hi2 format (their code bytes are the same). Also StoreRows' reader
threads (storeio.Reader, O_DIRECT where the file system allows it) on a small store of patterned records, without its
registered buffer: every record lands in its slot. Runs in the vLLM image:
   python3 -I test_exactsrc_cpu.py          (prints "EXACTSRC CPU: ALL PASS" or "EXACTSRC CPU: FAILED", exit 1)"""
import mmap
import os
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "store"))
from k31_engine import exactsrc, recfmt  # noqa: E402
from build_store import flat, kernel_rows, pairs  # noqa: E402
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import DeepGemmMegaMoEExperts as M  # noqa: E402

LATENT, INTER, N = 3584, 3072, 3
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


g = torch.Generator().manual_seed(7)
mk = kernel_rows(torch.device("cpu"))
rows = mk(N)
src = []
for r in range(N):
    t = {}
    for shard in ("w1", "w2", "w3"):
        out, inn = (LATENT, INTER) if shard == "w2" else (INTER, LATENT)
        packed = torch.randint(0, 256, (out, inn // 2), generator=g, dtype=torch.uint8)
        scale = torch.randint(100, 140, (out, inn // 32), generator=g, dtype=torch.uint8)
        t[shard] = (packed, scale)
        pre = "w2" if shard == "w2" else "w13"
        M._load_weight(M, rows[pre][r], packed.clone(), shard, False)
        M._load_weight(M, rows[pre + "s"][r], scale.clone(), shard, True)
    src.append(t)
fl = {k: flat(v) for k, v in rows.items()}
sizes = {k: v.shape[1] for k, v in fl.items()}
codes_b, sf_b = (sizes["w13"] + sizes["w2"]) // 2, sizes["w13s"] + sizes["w2s"]
rec_b = (codes_b + sf_b + 4095) // 4096 * 4096
k1 = {"format": recfmt.K1, "experts": 896, "record_bytes": rec_b, "codes_bytes": codes_b, "scale_bytes": sf_b,
      "native_bytes": sizes, "order": ["w13", "w2", "w13s", "w2s"],
      "shapes": {k: [list(v.shape[1:]), list(v.stride()[1:]), str(v.dtype)] for k, v in rows.items()}}
for lay in (k1, recfmt.layout_k2(k1)):
    hi = torch.zeros((N, lay["record_bytes"]), dtype=torch.uint8)
    lo = torch.zeros((N, recfmt.lo2_bytes(lay)), dtype=torch.uint8)
    c13 = sizes["w13"] // 2
    hi[:, :c13], hi[:, c13:codes_b] = pairs(fl["w13"]), pairs(fl["w2"])      # (the hi2 scales are not used here)
    lo[:, :c13], lo[:, c13:codes_b] = pairs(fl["w13"], low=True), pairs(fl["w2"], low=True)
    lo[:, codes_b:codes_b + sf_b] = torch.cat((fl["w13s"], fl["w2s"]), dim=1)
    name = recfmt.fmt(lay)
    for r in range(N):
        codes = exactsrc.merged_codes(hi[r], lo[r], lay)
        check(f"{name} expert {r}: merged code bytes = the loader's (w13 then w2)",
              torch.equal(codes, torch.cat((fl["w13"][r], fl["w2"][r]))))
        ct = exactsrc.checkpoint_tensors(hi[r], lo[r], lay)
        same = {f"{s}.{p}": torch.equal(ct[s][j], src[r][s][j]) and ct[s][j].shape == src[r][s][j].shape
                for s in ("w1", "w2", "w3") for j, p in enumerate(("weight_packed", "weight_scale"))}
        check(f"{name} expert {r}: the six checkpoint tensors rebuilt from the records = the ones that went in"
              + ("" if all(same.values()) else f" ({[k for k, v in same.items() if not v]} differ)"), all(same.values()))

# StoreRows' reads, the object built without CUDA (its staging buffer unregistered): 4 of 20 records per file
d = tempfile.mkdtemp()
R, RL, n = 8192, 12288, 4
for ext, size in (("hi2", R), ("lo2", RL)):
    with open(os.path.join(d, f"L05.{ext}"), "wb") as f:
        for e in range(20):
            f.write(bytes([(7 * e + (ext == "lo2")) % 256]) * size)
sr = object.__new__(exactsrc.StoreRows)
sr.store, sr.batch, sr.R, sr.RL = d, n, R, RL
sr.mm = mmap.mmap(-1, n * (R + RL))
sr.t = torch.frombuffer(sr.mm, dtype=torch.uint8)
sr.hi, sr.lo = sr.t[:n * R].view(n, R), sr.t[n * R:].view(n, RL)
sr.pool, sr.local, sr.readers, sr.lock = ThreadPoolExecutor(3), threading.local(), [], threading.Lock()
picks = [3, 17, 0, 9]
sr._read(5, picks)
check(f"StoreRows reads: records {picks} of L05.hi2 and L05.lo2 in their slots ({len(sr.readers)} reader threads)",
      all(bool((sr.hi[k] == 7 * e % 256).all()) and bool((sr.lo[k] == (7 * e + 1) % 256).all()) for k, e in enumerate(picks)))
sr._close_files()
check("StoreRows: no file left open after a layer", all(not rd.fds for rd in sr.readers))
sr.pool.shutdown()
print("EXACTSRC CPU: ALL PASS" if ok else "EXACTSRC CPU: FAILED")
sys.exit(0 if ok else 1)
