"""K31_COMMIT_CUDA=1 (docs/decode-kernels.md): RecoverSSM's state commit, every KDA layer and head, in one kernel of ours
(csrc/kdacommit.cu, built into engine/band/libkdacommit.so), in the place of vLLM's two Triton kernels: the states'
fold (26,496 programs) and the convolution states' compaction (9,936). vLLM's plan kernel runs before it as before.

How: the two kernels' names in the module (vllm.models.kimi_k3.nvidia.ops.recoverssm) launch through here. The compaction's
launch is held; the fold's launch runs the one kernel if the commit's layout is the served one (checked once per
context, logged), else both stock kernels as they were called. It runs where they ran: on the commit's own stream, in
their order, so whatever read the states after the stock commit (the KV store in CPU memory among them) reads these.

K31_KDA_ROWS (kdarows.py, default 1): the kernel's variant (5, 6 or 8 tokens a request at most) by the committing step's
rows, not the records' room, which stays their stride.

K31_COMMIT_CUDA is also a runtime flag (flags.py): 0 in the control file brings vLLM's kernels back while serving."""
import ctypes
import os
import sys

import torch

from . import kdarows

ON = os.environ.get("K31_COMMIT_CUDA", "0") == "1"
LIB = os.environ.get("K31_COMMIT_CUDA_LIB", "/engine/band/libkdacommit.so")
BLOCKS = int(os.environ.get("K31_COMMIT_CUDA_BLOCKS", "0") or 0)          # 0: one per SM
STOCK, STOCK_CONV = "_commit_kda_state_kernel", "_compact_conv_state_kernel"
K, HIST, MAXQ, MAXR = 128, 3, 8, 16
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"lib": None, "ctx": None, "static": {}, "held": None, "n": 0, "said": set()}


class _Args(ctypes.Structure):
    """csrc/kdacommit.cu Args, field by field."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("state", "state_slot", "corr", "corr_row", "kg", "kg_row", "conv",
                                               "conv_slot", "conv_ch", "conv_tok", "a_log", "dt_bias", "slots", "lens",
                                               "finals", "bounds", "blens")] + \
               [("lower", ctypes.c_float)] + \
               [(n, ctypes.c_int) for n in ("slot_stride", "layers", "heads", "h0", "nh", "reqs", "q")]


def lib():
    if _S["lib"] is None:
        so = ctypes.CDLL(LIB)
        if so.kdacommit_args_size() != ctypes.sizeof(_Args):
            raise RuntimeError(f"{LIB}: its arguments take {so.kdacommit_args_size()} bytes, this module's "
                               f"{ctypes.sizeof(_Args)}: rebuild it (build.sh)")
        so.kdacommit_launch.restype = ctypes.c_int
        so.kdacommit_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        _S["lib"] = so
    return _S["lib"]


def _say(key: str, msg: str) -> None:
    if key not in _S["said"]:
        _S["said"].add(key)
        _LOG(f"K31_COMMIT_CUDA: {msg}")


def check(ctx):
    """Why a KDARecoverSSMCommitContext's layout is not the kernel's, or None."""
    f32, bf16 = torch.float32, torch.bfloat16
    s, c, g, v = ctx.checkpoints[0], ctx.correction_caches[0], ctx.kg_caches[0], ctx.conv_states[0]
    heads = s.shape[1]
    q = c.shape[2]
    want = [
        (s.dtype == f32 and tuple(s.shape[1:]) == (heads, K, K) and tuple(s.stride()[1:]) == (K * K, K, 1),
         f"states {tuple(s.shape)} {s.dtype} strides {tuple(s.stride())}"),
        (c.dtype == f32 and tuple(c.shape[1:]) == (heads, q, K) and tuple(c.stride()[1:]) == (q * K, K, 1),
         f"corrections {tuple(c.shape)} {c.dtype}"),
        (g.dtype == bf16 and tuple(g.shape[1:]) == (heads, q, 2 * K) and tuple(g.stride()[1:]) == (2 * q * K, 2 * K, 1),
         f"keys and gates {tuple(g.shape)} {g.dtype}"),
        (v.dtype == bf16 and v.dim() == 3 and v.shape[1] == 3 * heads * K and ctx.conv_history_len == HIST
         and v.shape[2] >= q + HIST - 1, f"convolution states {tuple(v.shape)} {v.dtype}"),
        (ctx.lower_bound is not None, "an unbounded gate"),
        (getattr(ctx, "backend", "triton") == "triton", "vLLM's CuTe commit is in use"),
        (1 <= q <= MAXQ, f"{q} tokens per verify"),
        (ctx.commit_lens.dtype == torch.int32 and ctx.commit_lens.shape[0] <= MAXR, "the plan"),
        (tuple(ctx.A_log.shape) == (len(ctx.checkpoints), heads)
         and tuple(ctx.dt_bias.shape) == (len(ctx.checkpoints), heads, K), "gate parameters"),
    ]
    bad = [msg for ok, msg in want if not ok]
    for ts, ref in ((ctx.checkpoints, s), (ctx.correction_caches, c), (ctx.kg_caches, g)):
        if any(t.shape[1:] != ref.shape[1:] or t.stride()[1:] != ref.stride()[1:] or t.data_ptr() % 16 or
               t.stride(0) * t.element_size() % 16 for t in ts):
            bad.append("layers of different layouts, or off a 16-byte boundary")
            break
    return "; ".join(bad) or None


def _static(ctx):
    """The context's constant arguments, or None (stock kernels)."""
    key = id(ctx)
    had = _S["static"].get(key)
    if had is not None and had[0] is ctx:
        return had[1]
    why = check(ctx)
    a = None
    if why is None:
        a = _Args()
        keep = [ctx.A_log.detach().float().contiguous().clone(), ctx.dt_bias.detach().float().contiguous().clone()]
        a.a_log, a.dt_bias = keep[0].data_ptr(), keep[1].data_ptr()
        a.state, a.state_slot = ctx.state_base_addrs.data_ptr(), ctx.state_block_strides.data_ptr()
        a.corr, a.corr_row = ctx.correction_cache_base_addrs.data_ptr(), ctx.correction_cache_block_strides.data_ptr()
        a.kg, a.kg_row = ctx.kg_cache_base_addrs.data_ptr(), ctx.kg_cache_block_strides.data_ptr()
        a.conv, a.conv_slot = ctx.conv_state_base_addrs.data_ptr(), ctx.conv_state_block_strides.data_ptr()
        a.conv_ch, a.conv_tok = ctx.conv_state_dim_strides.data_ptr(), ctx.conv_state_token_strides.data_ptr()
        a.lens, a.finals = ctx.commit_lens.data_ptr(), ctx.final_state_indices.data_ptr()
        a.bounds, a.blens = ctx.boundary_state_indices.data_ptr(), ctx.boundary_recovery_lens.data_ptr()
        a.lower = float(ctx.lower_bound)
        a.layers, a.heads = len(ctx.checkpoints), ctx.checkpoints[0].shape[1]
        a.q = ctx.correction_caches[0].shape[2]
        a.keep = keep
        blocks = BLOCKS or torch.cuda.get_device_properties(ctx.checkpoints[0].device).multi_processor_count
        a.blocks = blocks
        _say("on", f"the KDA state commit and its convolution compaction as one kernel ({a.layers} layers x {a.heads} "
                   f"heads, up to {a.q} tokens, {blocks} blocks)")
    else:
        _say("off:" + why, f"vLLM's kernels ({why})")
    # (one entry per context, kept: each group of KDA layers has its own context (K31_DRAFT_KV_HOST puts the 69 KDA layers
    # in 2 groups), and a CUDA graph that captured a commit reads its arguments' tensors at every replay)
    _S["static"][key] = (ctx, a)
    return a


def launch(a, slots: torch.Tensor, reqs: int, h0: int, nh: int, rows: int = None) -> None:
    """The heads [h0, h0 + nh) (the engine: all of them) of every layer, for `reqs` requests whose source slots are `slots`.
    rows: the most rows a request had in the committing step (kdarows), which picks the variant; None: the room a.q."""
    a.slots, a.slot_stride, a.reqs, a.h0, a.nh = slots.data_ptr(), max(1, slots.stride(0)), reqs, h0, nh
    rc = lib().kdacommit_launch(torch.cuda.current_stream().cuda_stream, ctypes.byref(a), a.blocks,
                                kdarows.q_for(a.q, rows))
    if rc:
        raise RuntimeError(f"K31_COMMIT_CUDA: launch failed ({rc})")


class _Held:
    """Stands in for the stock compaction: its launch waits for the fold's (which follows it in the commit)."""

    def __init__(self, stock):
        self.stock = stock

    def __getitem__(self, grid):
        def run(*args, **kw):
            from . import flags
            if _S["ctx"] is None or _static(_S["ctx"]) is None or flags.get("K31_COMMIT_CUDA", "1") != "1":
                return self.stock[grid](*args, **kw)
            _S["held"] = True
        return run


class _Fold:
    """Stands in for the stock fold: one kernel for it and the held compaction."""

    def __init__(self, stock):
        self.stock = stock

    def __getitem__(self, grid):
        def run(*args, **kw):
            ctx, held = _S["ctx"], _S["held"]
            _S["held"] = None
            a = None if ctx is None else _static(ctx)
            if a is None or not held:
                return self.stock[grid](*args, **kw)
            launch(a, args[11], grid[1], 0, a.heads, kdarows.commit_rows())       # (args[11]: the requests' source slots)
            _S["n"] += 1
            if _S["n"] in (1, 1000):
                _LOG(f"K31_COMMIT_CUDA: {_S['n']} commits ({grid[1]} requests)")
        return run


def patch(module) -> None:
    """module: vllm.models.kimi_k3.nvidia.ops.recoverssm."""
    ctx_cls = getattr(module, "KDARecoverSSMCommitContext", None)
    if not ON or ctx_cls is None or getattr(module, "_k31_kc", False):
        return
    import inspect
    stock = getattr(module, STOCK)
    fn = getattr(stock, "fn", stock)
    names = getattr(stock, "arg_names", None) or list(inspect.signature(fn).parameters)
    if names[11] != "state_indices_ptr":
        raise RuntimeError(f"K31_COMMIT_CUDA: the stock commit's twelfth argument is {names[11]}, not state_indices_ptr")
    lib()                                    # (a missing or older library stops the start here, not a decode step)
    setattr(module, STOCK_CONV, _Held(getattr(module, STOCK_CONV)))
    setattr(module, STOCK, _Fold(stock))
    orig = ctx_cls.commit

    def commit(self, *a, _orig=orig, **kw):
        _S["ctx"], _S["held"] = self, None
        try:
            return _orig(self, *a, **kw)
        finally:
            _S["ctx"] = None
    ctx_cls.commit = commit
    module._k31_kc = True
    _LOG("K31_COMMIT_CUDA: RecoverSSM's KDA commit and convolution compaction through csrc/kdacommit.cu")
