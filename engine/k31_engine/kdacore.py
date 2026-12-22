"""K31_KDA_CORE=1 (docs/decode-kernels.md): the KDA layers' decode core as one kernel (csrc/kdacore.cu, built into
engine/band/libkdacore.so): f_b_proj, the short convolution, RecoverSSM's verify on FP32 states and the gated output
norm, for every forward whose rows are all speculative verify rows (the decode forwards). Every other call (prompts,
steps that mix a prompt chunk with decode rows, start-up's dummy forwards) runs vLLM's own KDA forward.

The kernel writes what vLLM's four kernels write (the outputs, the rolled convolution state, the verify records); the
commit after sampling is a kernel of its own (kdacommit.py). Its launch is captured in the decode forwards' CUDA graphs
like the kernels it replaces: the request slots and row offsets are read from vLLM's own metadata buffers at run time.

A layer takes the path when its parts are the served ones (checked at its first decode call, logged once): RecoverSSM
with the Triton kernels (FP32 states), no convolution bias, a bounded gate, f_b_proj in W8A16 on the split-K kernel,
the states' strides as vLLM allocates them.

csrc/kdacore.cu is derpk31duo's file (its comments name this repository's document): its fields for a decode split over two stations stay null here."""
import ctypes
import os
import sys

import torch

from . import kdarows

ON = os.environ.get("K31_KDA_CORE", "0") == "1"
PDL = os.environ.get("K31_PDL", "1") == "1"
LIB = os.environ.get("K31_KDA_CORE_LIB", "/engine/band/libkdacore.so")
K = 128
MAXQ = 8
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"lib": None, "n": 0, "said": set()}


class _Args(ctypes.Structure):
    """csrc/kdacore.cu KdaArgs, field by field."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("p", "qsl", "slots", "conv", "conv_w", "state", "a_log", "dt_bias",
                                               "fb", "fb_s", "nw", "corr", "kg", "out", "stamps", "bell", "ringst",
                                               "plan", "seq_ctr", "cnt", "status", "rstamp")] + \
               [(n, ctypes.c_ulonglong) for n in ("dst_base", "timeout_ns")] + \
               [(n, ctypes.c_longlong) for n in ("conv_slot", "conv_tok", "state_slot", "corr_row", "kg_row")] + \
               [(n, ctypes.c_int) for n in ("ld", "out_ld", "out_g", "cq", "ck", "cv", "cg", "cfa", "cbeta", "h0",
                                            "heads", "slot_stride", "q_rec")] + \
               [(n, ctypes.c_uint) for n in ("src_off", "ring_k", "tag", "payload", "bell_stride")] + \
               [("f16", ctypes.c_int), ("stamp_mask", ctypes.c_uint), ("trig", ctypes.c_int), ("dry", ctypes.c_int)] + \
               [(n, ctypes.c_float) for n in ("lower", "eps")]


def lib():
    if _S["lib"] is None:
        so = ctypes.CDLL(LIB)
        so.kdacore_args_size.restype = ctypes.c_int
        if so.kdacore_args_size() != ctypes.sizeof(_Args):
            raise RuntimeError(f"{LIB}: its arguments take {so.kdacore_args_size()} bytes, this module's "
                               f"{ctypes.sizeof(_Args)}: rebuild it (build.sh)")
        so.kdacore_launch.restype = ctypes.c_int
        so.kdacore_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int] * 4
        _S["lib"] = so
    return _S["lib"]


def _say(key: str, msg: str) -> None:
    if key not in _S["said"]:
        _S["said"].add(key)
        _LOG(f"K31_KDA_CORE: {msg}")


class Core:
    """One KDA layer's static operands. heads: the layer's heads; the states' and records' strides are read from the
    tensors. check(): the reason the layer keeps vLLM's kernels, or None."""

    def __init__(self, *, conv_state, state, conv_weight, A_log, dt_bias, fb, fb_s, norm_weight, records, lower, eps,
                 heads):
        a = self.a = _Args()
        dim = heads * K
        self.keep = (conv_state, state, conv_weight, A_log, dt_bias, fb, fb_s, records)
        self.nw = norm_weight.detach().float().contiguous().clone()
        a.conv, a.state, a.conv_w = conv_state.data_ptr(), state.data_ptr(), conv_weight.data_ptr()
        a.a_log, a.dt_bias, a.nw = A_log.data_ptr(), dt_bias.data_ptr(), self.nw.data_ptr()
        a.fb, a.fb_s = fb.data_ptr(), fb_s.data_ptr()
        a.corr, a.kg = records.correction.data_ptr(), records.key_gate.data_ptr()
        a.conv_slot, a.conv_tok = conv_state.stride(0), conv_state.stride(1)
        a.state_slot = state.stride(0)
        a.corr_row, a.kg_row = records.correction.stride(0), records.key_gate.stride(0)
        a.heads, a.q_rec = heads, records.correction.shape[2]
        a.lower, a.eps = float(lower), float(eps)
        self.heads, self.dim, self.q = heads, dim, a.q_rec

    @staticmethod
    def check(*, conv_state, state, conv_weight, A_log, dt_bias, fb, fb_s, norm_weight, records, lower, eps, heads):
        """Why these operands are not the kernel's, or None."""
        dim, q = heads * K, records.correction.shape[2]
        f32, bf16 = torch.float32, torch.bfloat16
        want = [
            (state.dtype == f32 and state.dim() == 4 and tuple(state.shape[1:]) == (heads, K, K)
             and tuple(state.stride()[1:]) == (K * K, K, 1), f"states {tuple(state.shape)} {state.dtype}"),
            (conv_state.dtype == bf16 and conv_state.dim() == 3 and conv_state.shape[2] == 3 * dim
             and conv_state.shape[1] >= q + 2 and conv_state.stride(2) == 1,
             f"convolution states {tuple(conv_state.shape)} {conv_state.dtype} strides {tuple(conv_state.stride())}"),
            (conv_weight.dtype == f32 and conv_weight.numel() == 12 * dim and conv_weight.shape[-1] == 4
             and conv_weight.is_contiguous(), f"convolution taps {tuple(conv_weight.shape)} {conv_weight.dtype}"),
            (A_log.dtype == f32 and A_log.numel() == heads and dt_bias.dtype == f32 and dt_bias.numel() == dim
             and dt_bias.is_contiguous(), "gate parameters"),
            (fb is not None and fb.dtype == torch.float8_e4m3fn and tuple(fb.shape) == (dim, K) and fb.is_contiguous()
             and fb_s is not None and fb_s.dtype == bf16 and fb_s.numel() == dim and fb_s.is_contiguous(),
             "f_b_proj is not W8A16"),
            (norm_weight is not None and norm_weight.numel() == K, "the output norm's weight"),
            (lower is not None, "an unbounded gate"),
            (1 <= q <= MAXQ, f"{q} rows per verify"),
            (tuple(records.correction.stride()[1:]) == (q * K, K, 1)
             and tuple(records.key_gate.stride()[1:]) == (2 * q * K, 2 * K, 1)
             and records.correction.dtype == f32 and records.key_gate.dtype == bf16, "verify records"),
        ]
        bad = [msg for ok, msg in want if not ok]
        if not bad and any(t.data_ptr() % 16 for t in (state, conv_weight, fb)):
            bad.append("an operand off a 16-byte boundary")
        return "; ".join(bad) or None

    def launch(self, p: torch.Tensor, qsl: torch.Tensor, slots: torch.Tensor, out: torch.Tensor, h0: int = 0,
               nh: int = None, pdl: bool = None, rows: int = None) -> None:
        """The heads [h0, h0 + nh) (the engine: all of them) for the requests of `slots` [B] (rows qsl[b] .. qsl[b + 1] - 1
        of p). p: in_proj's output [T, columns q | k | v | gate | f_a | beta] BF16, rows any distance apart; out [T, >= nh *
        128] BF16, head h0 + i in columns 128 i .. 128 i + 127. rows: the most rows a request has in this call (kdarows: the
        step's bound; at a capture, the rows the graph replays), which picks the kernel's variant; None: the records' room."""
        a, d = self.a, self.dim
        nh = self.heads - h0 if nh is None else nh
        a.cq, a.ck, a.cv, a.cg = h0 * K, d + h0 * K, 2 * d + h0 * K, 3 * d + h0 * K
        a.cfa, a.cbeta = 4 * d, 4 * d + K + h0
        a.p, a.ld = p.data_ptr(), p.stride(0) if p.shape[0] > 1 else p.shape[1]
        a.out, a.out_ld, a.out_g = out.data_ptr(), out.stride(0) if out.shape[0] > 1 else out.shape[1], 8 * K
        a.qsl, a.slots, a.slot_stride, a.h0 = qsl.data_ptr(), slots.data_ptr(), max(1, slots.stride(0)), h0
        if (p.data_ptr() + 2 * a.cfa) % 16 or (2 * a.ld) % 16:
            raise RuntimeError("K31_KDA_CORE: in_proj's rows are not on 16-byte boundaries")
        rc = lib().kdacore_launch(torch.cuda.current_stream().cuda_stream, ctypes.byref(a), nh, slots.shape[0],
                                  kdarows.q_for(self.q, rows), int(PDL if pdl is None else pdl))
        if rc:
            raise RuntimeError(f"K31_KDA_CORE: launch failed ({rc})")
        _S["n"] += 1


def _layer_operands(layer) -> dict:
    conv_state, state = layer.kv_cache[:2]
    w8 = getattr(layer.f_b_proj, "_k31_w8", None)
    q, sc = (w8[0], w8[1]) if w8 is not None and isinstance(w8[0], torch.Tensor) else (None, None)
    return dict(conv_state=conv_state, state=state, conv_weight=layer.conv1d.weight, A_log=layer.A_log,
                dt_bias=layer.dt_bias, fb=q, fb_s=sc, norm_weight=layer.o_norm.weight, records=layer.recoverssm_records,
                lower=layer.gate_lower_bound, eps=layer.o_norm.eps, heads=layer.local_num_heads)


def core_of(layer):
    """The layer's Core, or None (vLLM's kernels); decided at its first decode call, again if its KV cache moves."""
    kv = getattr(layer, "kv_cache", None)
    if not isinstance(kv, (list, tuple)) or len(kv) < 2:
        return None
    key = (kv[0].data_ptr(), kv[1].data_ptr())
    had = getattr(layer, "_k31_core", None)
    if had is not None and had[0] == key:
        return had[1]
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    why = None
    if not layer.use_recoverssm or layer.recoverssm_backend != "triton":
        why = "RecoverSSM's Triton kernels are not in use"
    elif is_conv_state_dim_first() or layer.conv1d.bias is not None or layer.tp_size != 1 or layer.gemm_rs_ar:
        why = "another convolution state layout, a convolution bias or tensor parallelism"
    core = None
    if why is None:
        ops = _layer_operands(layer)
        why = Core.check(**ops)
        if why is None:
            core = Core(**ops)
    layer._k31_core = (key, core)
    if core is None:
        _say("off:" + why, f"layer {layer.prefix}: vLLM's kernels ({why})")
    else:
        by = ", the variant by the step's rows (K31_KDA_ROWS)" if kdarows.ON and core.q > kdarows.FLOOR else ""
        _say("on", f"the KDA decode core as one kernel ({core.heads} heads, up to {core.q} rows per request{by}"
                   f"{', programmatic launch' if PDL else ''})")
    return core


def verify_metadata(layer):
    """This forward's KDA metadata when all its rows are verify rows (and the call may run inside a whole-forward
    graph or eagerly), else None."""
    from vllm.forward_context import get_forward_context
    fc = get_forward_context()
    md = fc.attn_metadata
    m = md.get(layer.prefix) if isinstance(md, dict) else None
    if m is None or getattr(m, "num_spec_decodes", 0) <= 0 or m.num_prefills or m.num_decodes or \
            m.spec_state_indices_tensor is None or m.spec_query_start_loc is None:
        return None
    if torch.cuda.is_current_stream_capturing():
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        from vllm.config import CUDAGraphMode
        if BreakableCUDAGraphCapture.is_active() and fc.cudagraph_runtime_mode != CUDAGraphMode.FULL:
            return None                      # (a piecewise capture: vLLM's core breaks the graph there)
    return m


def patch(module) -> None:
    """vllm.models.kimi_k3.nvidia.kda"""
    cls = module.KimiK3DeltaAttention
    orig = cls.forward
    if getattr(orig, "_k31_core", False):
        return
    lib()                                    # (a missing or older library stops the start here, not a decode step)

    def forward(self, hidden_states, positions):
        m = verify_metadata(self)
        core = core_of(self) if m is not None else None
        if core is None:
            return orig(self, hidden_states, positions)
        p = self.in_proj_qkvgfab(hidden_states)[0]
        out = torch.empty((hidden_states.shape[0], core.dim), dtype=hidden_states.dtype, device=hidden_states.device)
        n = m.num_spec_decodes
        core.launch(p, m.spec_query_start_loc[: n + 1], m.spec_state_indices_tensor[:n, 0], out,
                    rows=kdarows.rows_of(m))
        return self.o_proj(out)[0]

    forward._k31_core = True
    cls.forward = forward
    _LOG("K31_KDA_CORE: decode forwards run the KDA layers' core as one kernel (csrc/kdacore.cu)")
