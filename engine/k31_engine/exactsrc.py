"""The experts in GPU memory rebuilt from the record store instead of read from the official checkpoint
(K31_EXACT_SRC=store, since 1.8), so that a station needs only the record store once it is built.

Each expert's MXFP4 codes are split in the record store (store/build_store.py): the top two bits of every 4-bit code
in its hi2 record (the 2-bit copy that CPU memory and the RTX hold) and the bottom two in its lo2 record, which also
holds the exact scale bytes. The promotion merge (stager.merge) puts the two back together into a kernel-layout row;
promotions into GPU memory already use it, and its rows are the rows vLLM's own loader writes from the checkpoint, bit
for bit (tests/check_exact_src_cpu.py on the CPU, tests/test_exact_src_gpu.py on the GB300 for every expert a profile
starts with). `StoreRows.write_rows` does the same for the rows bound at start-up: the records of a batch of
experts are read into registered host memory (storeio.Reader: O_DIRECT where the file system allows it, as every
record read of the engine) and merged into their rows on the current stream.

For the start-up self-check, which has no checkpoint to compute its reference from: `checkpoint_tensors` turns an
expert's two records back into the checkpoint's six tensors (vLLM's kernel layout undone), so the check of the kernel
against float32 formulas runs on the same weights as with the checkpoint, and `check_rows` compares bound rows with
their records byte for byte.
"""
import mmap
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import torch

from . import recfmt, storeio


def _pread_all(fd: int, view: memoryview, pos: int, what: str) -> None:
    while view:
        n = os.preadv(fd, [view], pos)
        if n <= 0:
            raise IOError(f"short read in {what} at {pos}")
        view, pos = view[n:], pos + n


class StoreRows:
    """Rows from hi2 + lo2 records, `batch` experts at a time through one registered staging buffer."""

    def __init__(self, store: str, layout: dict, batch: int = 16, workers: int = 8, blocks: int = 152):
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
        self.store, self.layout, self.batch, self.blocks = store, layout, batch, blocks
        self.R, self.RL = layout["record_bytes"], recfmt.lo2_bytes(layout)
        self.mm = mmap.mmap(-1, batch * (self.R + self.RL))       # page-aligned, records are 4 KiB multiples
        self.t = torch.frombuffer(self.mm, dtype=torch.uint8)
        if int(torch.cuda.cudart().cudaHostRegister(self.t.data_ptr(), self.t.numel(), 0x3)) != 0:
            raise RuntimeError(f"K31_EXACT_SRC=store: could not pin {self.t.numel() >> 20} MiB of host memory for "
                               f"the records")
        self.dv = get_accelerator_view_from_cpu_tensor(self.t)
        self.hi = self.t[:batch * self.R].view(batch, self.R)
        self.lo = self.t[batch * self.R:].view(batch, self.RL)
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="k31-exactsrc")
        self.local = threading.local()
        self.readers, self.lock = [], threading.Lock()
        self.last_bytes = 0

    def _read_one(self, path: str, arr, pos: int) -> int:
        rd = getattr(self.local, "rd", None)
        if rd is None:                                   # one reader per thread (storeio.Reader is not shared)
            rd = self.local.rd = storeio.Reader(timed=False)
            with self.lock:
                self.readers.append(rd)
        return rd.read(path, arr, pos)

    def _read(self, layer: int, experts) -> None:
        hi2, lo2 = (os.path.join(self.store, f"L{layer:02d}.{x}") for x in ("hi2", "lo2"))
        jobs = [self.pool.submit(self._read_one, hi2, self.hi[k].numpy(), e * self.R) for k, e in enumerate(experts)]
        jobs += [self.pool.submit(self._read_one, lo2, self.lo[k].numpy(), e * self.RL) for k, e in enumerate(experts)]
        for j in jobs:
            j.result()

    def write_rows(self, layer: int, experts, mod, row0: int, dev) -> int:
        """experts[i] -> row row0 + i of the module's kernel tensors. Returns the bytes read."""
        from .stager import merge
        base = self.dv.data_ptr()
        lo0 = base + self.batch * self.R
        n = 0
        stream = torch.cuda.current_stream(dev)
        for i in range(0, len(experts), self.batch):
            chunk = experts[i:i + self.batch]
            stream.synchronize()                          # the previous chunk's merges read the staging buffer
            self._read(layer, chunk)
            for k in range(len(chunk)):
                merge(base + k * self.R, lo0 + k * self.RL, mod, row0 + i + k, self.layout, blocks=self.blocks)
            n += len(chunk) * (self.R + self.RL)
        stream.synchronize()
        self._close_files()                               # a layer's two files: no descriptors kept between layers
        self.last_bytes = n
        return n

    def _close_files(self) -> None:
        with self.lock:
            for rd in self.readers:
                rd.close()

    def close(self) -> None:
        self.pool.shutdown()
        self._close_files()
        torch.cuda.cudart().cudaHostUnregister(self.t.data_ptr())
        del self.dv, self.hi, self.lo, self.t
        self.mm.close()


def read_records(store: str, layer: int, experts, layout: dict):
    """The hi2 and lo2 records of `experts` of one layer: (uint8 [n, record bytes], uint8 [n, lo2 record bytes]) on
    the CPU (a few dozen records for the self-check; plain reads)."""
    R, RL = layout["record_bytes"], recfmt.lo2_bytes(layout)
    out = []
    for ext, size in (("hi2", R), ("lo2", RL)):
        t = torch.empty((len(experts), size), dtype=torch.uint8)
        fd = os.open(os.path.join(store, f"L{layer:02d}.{ext}"), os.O_RDONLY)
        try:
            for k, e in enumerate(experts):
                _pread_all(fd, memoryview(t[k].numpy()), int(e) * size, f"L{layer:02d}.{ext}")
        finally:
            os.close(fd)
        out.append(t)
    return out[0], out[1]


def merged_codes(hi: torch.Tensor, lo: torch.Tensor, layout: dict) -> torch.Tensor:
    """The code bytes (w13 then w2, memory order) of an expert's row from its hi2 and lo2 records (either hi2 format:
    the code bytes come first in both). Record byte j holds four 2-bit pairs, lo(2j) | hi(2j) << 2 | lo(2j+1) << 4 |
    hi(2j+1) << 6 (the low / high nibble of native byte 2j or 2j + 1): hi2 has each nibble's top two bits, lo2 the bottom
    two; nibble = (top << 2) | bottom."""
    c = layout["codes_bytes"]
    h, l_ = hi[:c].to(torch.int32), lo[:c].to(torch.int32)
    nib = [(((h >> (2 * k)) & 3) << 2) | ((l_ >> (2 * k)) & 3) for k in range(4)]
    return torch.stack((nib[0] | (nib[1] << 4), nib[2] | (nib[3] << 4)), dim=-1).reshape(-1).to(torch.uint8)


def checkpoint_tensors(hi: torch.Tensor, lo: torch.Tensor, layout: dict) -> dict:
    """An expert's six checkpoint tensors from its hi2 and lo2 records, as ckpt.Experts.read_layer gives them:
    {"w1" / "w2" / "w3": (weight_packed uint8 [out, in / 2], weight_scale uint8 [out, in / 32])}, on the records'
    device. vLLM's kernel layout (DeepGemmMegaMoEExperts._load_weight) undone: w1 and w3 share w13 in alternating
    blocks of 8 rows; the scale bytes go four to an int32 word along K, the words are stored MN-major and their rows
    permuted in groups of 128 (w13: also interleaved by w1 / w3). Kimi K3.1 Pro's MXFP4 has one scale per 32 values,
    so no scale is repeated and the inverse is exact."""
    sh, nb, c = layout["shapes"], layout["native_bytes"], layout["codes_bytes"]
    (n13, k13), (n2, k2) = sh["w13"][0], sh["w2"][0]                 # code bytes per row: [2I, H / 2], [H, I / 2]
    (r13, q13), (r2, q2) = sh["w13s"][0], sh["w2s"][0]               # scale words: [2I, H / 128], [H, I / 128]
    assert r13 == n13 and r2 == n2 and k13 == 64 * q13 and k2 == 64 * q2, "one scale per 32 values, rows as codes"
    codes = merged_codes(hi, lo, layout)
    w13 = codes[:nb["w13"]].view(n13, k13)
    w2 = codes[nb["w13"]:nb["w13"] + nb["w2"]].view(n2, k2)
    sf = lo[c:c + nb["w13s"] + nb["w2s"]].clone()                     # exact scale bytes, the words' memory order
    s13 = sf[:nb["w13s"]].view(torch.int32).view(q13, r13).t()       # [rows, K groups] over [K groups][rows]
    s2 = sf[nb["w13s"]:].view(torch.int32).view(q2, r2).t()
    out = {}
    for half, shard in ((0, "w1"), (1, "w3")):
        # codes: checkpoint row r of shard `half` is w13 row 16 (r // 8) + 8 half + r % 8
        p = w13.view(-1, 2, 8, k13)[:, half].reshape(-1, k13)
        # scales: checkpoint row 64 b + 16 j + 8 q + m is w13 scale row 128 b + 64 q + 32 half + 4 m + j
        s = s13.reshape(-1, 2, 2, 8, 4, q13)[:, :, half].permute(0, 3, 1, 2, 4).reshape(-1, q13)
        out[shard] = (p, s.contiguous().view(torch.uint8))
    s = s2.reshape(-1, 32, 4, q2).transpose(1, 2).reshape(-1, q2)    # row 128 b + 32 j + i is scale row 128 b + 4 i + j
    out["w2"] = (w2, s.contiguous().view(torch.uint8))
    return out


def check_rows(mod, rows_experts, hi: torch.Tensor, lo: torch.Tensor, layout: dict) -> list:
    """Bound rows against their records (hi[k], lo[k] for rows_experts[k] = (row, expert)): [(row, expert, what
    differs)] for the rows that differ: the code bytes of w13 and w2, and the scale bytes as the row holds them
    (decoded to UE8M0 when the rows hold 6-bit codes)."""
    from .stager import _row_bytes
    from . import stager2
    nb = layout["native_bytes"]
    c, sf = layout["codes_bytes"], nb["w13s"] + nb["w2s"]
    dev = mod.w13_weight.device
    bad = []
    for k, (row, e) in enumerate(rows_experts):
        h, l_ = hi[k].to(dev), lo[k].to(dev)
        got = torch.cat((_row_bytes(mod.w13_weight, row), _row_bytes(mod.w2_weight, row)))
        what = []
        if not torch.equal(got, merged_codes(h, l_, layout)):
            what.append("codes")
        if not torch.equal(stager2.row_scales(mod, row).to(dev), l_[c:c + sf]):
            what.append("scales")
        if what:
            bad.append((row, e, what))
    return bad
