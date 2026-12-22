"""The two query kernels of K31_DSA_CHAIN (dsachain.py; docs/decode-kernels.md): csrc/dsaq.cu, built into
engine/band/libdsaq.so. Both read qkv_a's rows: query() makes the attention's query and the MLA cache's new rows (the q_a
norm, q_b in int8, W_UK, E4M3); index() makes the indexer's query and the index keys' new rows (the q_a norm, wq in int8,
E4M3). A launch takes up to 8 rows; a call of more is one launch after another. From DerpK31Duo."""
import ctypes
import os

import torch

PDL = os.environ.get("K31_PDL", "1") == "1"
LIB = os.environ.get("K31_DSAQ_LIB", "/engine/band/libdsaq.so")
MAXT, STEP = 24, 8                                         # most rows of a call, and of a launch
_S: dict = {"lib": None}


class _Qry(ctypes.Structure):
    """csrc/dsaq.cu QryArgs, field by field."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("w", "scale", "p", "gq", "gkv", "uk", "query", "kv", "slots")] + \
               [(n, ctypes.c_longlong) for n in ("uk_head", "kv_block")] + \
               [(n, ctypes.c_int) for n in ("T", "ld", "q_heads", "page", "h0", "nh")] + \
               [("eps", ctypes.c_float)]


class _Idx(ctypes.Structure):
    """csrc/dsaq.cu IdxArgs, field by field."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("w", "scale", "p", "gq", "wkv", "nw", "nb", "cache", "slots", "q_out",
                                               "w_out")] + [("cache_page", ctypes.c_longlong)] + \
               [(n, ctypes.c_int) for n in ("T", "ld", "kld")] + [(n, ctypes.c_float) for n in ("eps", "eps_k")]


def lib():
    if _S["lib"] is None:
        so = ctypes.CDLL(LIB)
        for name, st in (("dsaq_qry_size", _Qry), ("dsaq_idx_size", _Idx)):
            f = getattr(so, name)
            f.restype = ctypes.c_int
            if f() != ctypes.sizeof(st):
                raise RuntimeError(f"{LIB}: {st.__name__} takes {f()} bytes there, {ctypes.sizeof(st)} here: rebuild it "
                                   f"(build.sh)")
        for name in ("dsaq_query", "dsaq_index"):
            f = getattr(so, name)
            f.restype, f.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        _S["lib"] = so
    return _S["lib"]


def _launch(name: str, a) -> None:
    rc = getattr(lib(), name)(torch.cuda.current_stream().cuda_stream, ctypes.byref(a), int(PDL))
    if rc:
        raise RuntimeError(f"K31_DSA_CHAIN: {name} failed ({rc})")


def _ld(t: torch.Tensor) -> int:
    return t.stride(0) if t.shape[0] > 1 else t.shape[1]


def query(qb, p, q_norm, kv_norm, w_uk, out, kv, slots, eps: float) -> None:
    """qb: q_b's w8i.I8W (18,432 x 1,536, spw 4); p: qkv_a's rows, BF16 [T, >= 2112]; w_uk: BF16 [96, 128, 512]; out: the
    E4M3 query buffer, uint8 [>= T, 128, 576] (its first 96 heads written); kv: the MLA cache, uint8 [blocks, tokens,
    576]; slots: int64 [T], each token's row of it (< 0: none)."""
    T, ld = p.shape[0], _ld(p)
    assert qb.spw == 4 and (qb.N, qb.K) == (18432, 1536) and T <= MAXT
    for r in range(0, T, STEP):
        _launch("dsaq_query", _Qry(
            qb.q.data_ptr(), qb.s.data_ptr(), p.data_ptr() + 2 * r * ld, q_norm.data_ptr(), kv_norm.data_ptr(),
            w_uk.data_ptr(), out.data_ptr() + r * out.stride(0), kv.data_ptr(), slots.data_ptr() + 8 * r, w_uk.stride(0),
            kv.stride(0), min(STEP, T - r), ld, out.shape[1], kv.shape[1], 0, 96, eps))


def index(wq, p, wkv, q_norm, k_weight, k_bias, cache, slots, eps: float, eps_k: float):
    """wq: the indexer's query projection as w8i.I8W (4,096 x 1,536, spw 4); wkv: BF16 [T, >= 160] (index key 128 | head
    weights 32); cache: the index cache, uint8 [pages, 64, 132]; slots: int64 [T] (< 0: none). Returns (the E4M3 index
    query [T, 32, 128], the head weights [T, 32] BF16)."""
    T, ld, kld = p.shape[0], _ld(p), _ld(wkv)
    assert wq.spw == 4 and (wq.N, wq.K) == (4096, 1536) and T <= MAXT and tuple(cache.shape[1:]) == (64, 132)
    q8 = torch.empty((T, 32, 128), dtype=torch.float8_e4m3fn, device=p.device)
    hw = torch.empty((T, 32), dtype=torch.bfloat16, device=p.device)
    for r in range(0, T, STEP):
        _launch("dsaq_index", _Idx(
            wq.q.data_ptr(), wq.s.data_ptr(), p.data_ptr() + 2 * r * ld, q_norm.data_ptr(), wkv.data_ptr() + 2 * r * kld,
            k_weight.data_ptr(), k_bias.data_ptr(), cache.data_ptr(), slots.data_ptr() + 8 * r,
            q8.data_ptr() + 4096 * r, hw.data_ptr() + 64 * r, cache.stride(0), min(STEP, T - r), ld, kld, eps, eps_k))
    return q8, hw
