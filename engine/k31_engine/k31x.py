"""1.6, K: designs C1 and C3 of Fable round 15 as a compile-time build. The K build of the MegaMoE fork's headers
(overlay/megamoe_k31_k: v1.4's headers plus C1's and C3's blocks; k31.sh mounts it only with one of the flags below)
reads the layer's extension block (k31x in its impls header), one per MoE layer, after the layer's clone table and the
table's tail (control words 14-15 point at the table; sf6rows.attach allocates it with room for this block only when a
flag asks for it). Without the flags nothing here runs and the server compiles v1.4's kernel.

  K31_MM_ALLT=1        C1: decode calls (at most 16 rows) read their tokens in place: the routed first GEMM takes every
                       row of the call from the input token buffer (no pulls), each (expert, token) product as before
  K31_MM_FEW_COMBINE=1 C3: a decode call's combine runs on as few CTAs as hold its items, the others leave early
The block (1.5's layout, wip/w15e): [0] magic "K31X", [4] flags, [8..80) 1.5's band fold and counts words (not read by
the K build); C1's per-CTA token map clones from DESC_OFFSET.
"""
import os

import torch

MAGIC = 0x5831334B              # "K31X"
CTL_BIT = 8                     # control word 11 bit 3: the clone table carries the block (the kernel reads it only then)
ALLT, FEW_COMBINE = 1, 2
MAX_SMS = 160
OFFSET = 160 * 4 * 128 + 4 * 128 + 128      # sf6.CLONE_BYTES + sf6.TAIL_BYTES: where the block starts in the table
DESC_OFFSET = 256                           # C1: the per-CTA clones of the L1 token map
EXT_BYTES = DESC_OFFSET + MAX_SMS * 128     # the block with its clone slots
FIELDS = {"magic": (0, 4), "flags": (4, 4)}
K_MARK = "// K>> K31_MM_K"                  # the K build's blocks start with this line (tests/test_k_cpu.py)
K_HEADER = "impls/sm100_fp8_fp4_mega_moe_situ.cuh"


def env_flags() -> int:
    """The flags K31_MM_ALLT / K31_MM_FEW_COMBINE ask for (0: no block, v1.4's tables and kernel)."""
    f = 0
    if os.environ.get("K31_MM_ALLT", "0") == "1":
        f |= ALLT
    if os.environ.get("K31_MM_FEW_COMBINE", "0") == "1":
        f |= FEW_COMBINE
    return f


def block(tbl: torch.Tensor) -> torch.Tensor:
    """The extension block of a clone table (uint8, as sf6rows.attach allocates it with a flag set)."""
    assert tbl.dtype == torch.uint8 and tbl.numel() >= OFFSET + EXT_BYTES, "the clone table has no K31X block"
    return tbl[OFFSET:OFFSET + EXT_BYTES]


def _put(blk: torch.Tensor, name: str, value: int) -> None:
    off, size = FIELDS[name]
    blk[off:off + size].view(torch.int32).fill_(value)


def _get(blk: torch.Tensor, name: str) -> int:
    off, size = FIELDS[name]
    return int(blk[off:off + size].view(torch.int32).item()) & 0xFFFFFFFF


def write(tbl: torch.Tensor, flags: int) -> None:
    """A fresh block (magic, flags) in the table."""
    blk = block(tbl)
    blk.zero_()
    _put(blk, "magic", MAGIC)
    _put(blk, "flags", flags & (ALLT | FEW_COMBINE))


def header_check(root: str = None) -> str:
    """The MegaMoE header the JIT compiles (deep_gemm's include tree, or `root`) is the K build: without it the flags
    would ask a v1.4 kernel for C1 / C3 and it would ignore them (a RuntimeError instead). Returns the path checked."""
    if root is None:
        from vllm.utils.deep_gemm import _import_deep_gemm
        root = os.path.join(os.path.dirname(os.path.abspath(_import_deep_gemm().__file__)), "include", "deep_gemm")
    p = os.path.join(root, K_HEADER)
    try:
        with open(p) as f:
            ok = K_MARK in f.read()
    except OSError:
        ok = False
    if not ok:
        raise RuntimeError(f"K31_MM_ALLT / K31_MM_FEW_COMBINE: {p} is not the K build of the fork's headers (k31.sh "
                           f"mounts overlay/megamoe_k31_k's headers with either flag and MEGAMOE_FORK=1)")
    return p
