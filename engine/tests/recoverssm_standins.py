"""Plain-torch stand-ins for the four GPU entry points of vLLM's KDA RecoverSSM path (--use-replayssm), transcribed
from the image's kernels. They let test_recoverssm_kernels.py (K31_TEST_CPU_STANDIN=1) and test_ssmcheck_cpu.py run
their own logic (slots, windows, expected columns, the checker's bookkeeping) on CPU before they meet a GPU, and they
are a short executable description of the mechanism. They do NOT test vLLM's kernels.

  causal_conv1d_update      vllm/model_executor/layers/mamba/ops/causal_conv1d.py (varlen, speculative window)
  fused_recurrent_kda       vllm/models/kimi_k3/nvidia/ops/third_party/kda/fused_recurrent.py (a state slot per row)
  kda_recoverssm_verify     vllm/models/kimi_k3/nvidia/ops/recoverssm.py (the checkpoint is read, never written)
  KDARecoverSSMCommitContext.commit   the same file: the commit plan, the convolution window moved to offset 0, the
                            state fold S_c = S_0 * prod(decay) + sum_t u_t kn_t * prod_{s>t} decay_s (newest row first),
                            and in prefix-cache ("align") mode the state at a 16,384-token boundary when it is reached

Layouts as in the server: the convolution state is stored (slots, state_len, dim) and handed to the kernels as the
transposed view (slots, dim, state_len); the recurrent state is (slots, heads, V, K) float32; slot 0 is the null block.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

NULL = 0


def causal_conv1d_update(x, conv_state, weight, bias=None, activation=None, conv_state_indices=None,
                         num_accepted_tokens=None, query_start_loc=None, max_query_len=-1, null_block_id=NULL,
                         validate_data=False, out=None):
    """x [T, dim]; conv_state (slots, dim, state_len) view; weight (dim, width). Per request: the history is the
    width - 1 entries at offset accepted - 1; the outputs are conv + SiLU over [history, rows]; the state becomes
    [history[1:], rows] from offset 0."""
    width = weight.shape[1]
    res = out if out is not None else torch.empty_like(x)
    w = weight.float()
    for b in range(conv_state_indices.shape[0]):
        slot = int(conv_state_indices[b])
        lo, hi = int(query_start_loc[b]), int(query_start_loc[b + 1])
        n = hi - lo
        if slot <= null_block_id or n == 0:
            continue
        off = int(num_accepted_tokens[b]) - 1 if num_accepted_tokens is not None else 0
        st = conv_state[slot]
        hist = st[:, off: off + width - 1].float().clone()
        rows = x[lo:hi].float().t()
        seq = torch.cat([hist, rows], dim=1)
        y = torch.stack([(w * seq[:, t: t + width]).sum(1) for t in range(n)], 0)
        if bias is not None:
            y = y + bias.float()
        if activation in ("silu", "swish", True):
            y = F.silu(y)
        res[lo:hi] = y.to(res.dtype)
        new = torch.cat([hist[:, 1:], rows], dim=1)
        st[:, : new.shape[1]] = new.to(st.dtype)
    return res


def _decay(raw_g, bias, A, lb):
    return (lb * torch.sigmoid(A * (raw_g + bias))).exp()


def _step(S, k, v, raw_g, raw_beta, bias, A, lb, div):
    """One row of the gated delta rule: decay the state, correct it toward v along the normalized key."""
    n2 = (k * k).sum(-1, keepdim=True) + 1e-6
    kn = k / n2.sqrt() if div else k * n2.rsqrt()
    S = S * _decay(raw_g, bias, A, lb)[:, None, :]
    u = (v - (S * kn[:, None, :]).sum(-1)) * torch.sigmoid(raw_beta)[:, None]
    return S + u[:, :, None] * kn[:, None, :], u


def _query(q, K, div):
    n2 = (q * q).sum(-1, keepdim=True) + 1e-6
    return (q / n2.sqrt() if div else q * n2.rsqrt()) * K ** -0.5


def fused_recurrent_kda(q, k, v, raw_g, raw_beta, A_log, dt_bias, lower_bound, initial_state, cu_seqlens,
                        ssm_state_indices, num_accepted_tokens=None, out=None, fuse_gate=None):
    """The native speculative kernel: request n starts from slot [n, accepted - 1] and stores the state after its
    row t in slot [n, t]. A request whose starting slot is null gets a zero first output row and nothing else."""
    H, K = q.shape[2], q.shape[3]
    A = A_log.float().exp()[:, None]
    bias = dt_bias.float().view(H, K)
    if out is None:
        out = torch.empty_like(v)
    for n in range(cu_seqlens.numel() - 1):
        lo, hi = int(cu_seqlens[n]), int(cu_seqlens[n + 1])
        if hi == lo:
            continue
        init = int(num_accepted_tokens[n]) - 1 if num_accepted_tokens is not None else 0
        si = int(ssm_state_indices[n, init])
        if si <= 0:
            out[0, lo] = 0
            continue
        S = initial_state[si].float().clone()
        for t in range(lo, hi):
            S, _ = _step(S, k[0, t].float(), v[0, t].float(), raw_g[0, t].float(), raw_beta[0, t].float(), bias, A,
                         lower_bound, True)
            out[0, t] = (S * _query(q[0, t].float(), K, True)[:, None, :]).sum(-1).to(out.dtype)
            fi = int(ssm_state_indices[n, t - lo])
            if fi > 0:
                initial_state[fi] = S.to(initial_state.dtype)
    return out, initial_state


@dataclass(frozen=True)
class KDARecoverSSMRecords:
    correction: torch.Tensor     # [reqs, H, Q, V] float32
    key_gate: torch.Tensor       # [reqs, H, Q, 2K] activation dtype

    @classmethod
    def allocate(cls, max_num_reqs, num_heads, spec_query_len, head_dim, dtype, device):
        shape = (max_num_reqs, num_heads, spec_query_len)
        return cls(torch.zeros((*shape, head_dim), dtype=torch.float32, device=device),
                   torch.zeros((*shape, 2 * head_dim), dtype=dtype, device=device))


def kda_recoverssm_verify(q, k, v, raw_g, raw_beta, A_log, dt_bias, lower_bound, checkpoint_state, records,
                          query_start_loc, state_indices, spec_query_len, out=None):
    """The verify: the rows' outputs from the checkpoint, which is never written; per row the correction u_t, the
    key and the raw gate go into the request's records. A null request gets zero outputs on all its rows."""
    H, K = q.shape[2], q.shape[3]
    A = A_log.float().exp()[:, None]
    bias = dt_bias.float().view(H, K)
    if out is None:
        out = torch.empty_like(v)
    for b in range(state_indices.shape[0]):
        lo, hi = int(query_start_loc[b]), int(query_start_loc[b + 1])
        si = int(state_indices[b])
        if si <= NULL:
            out[0, lo:hi] = 0
            continue
        S = checkpoint_state[si].float().clone()
        for t in range(lo, hi):
            S, u = _step(S, k[0, t].float(), v[0, t].float(), raw_g[0, t].float(), raw_beta[0, t].float(), bias, A,
                         lower_bound, False)
            out[0, t] = (S * _query(q[0, t].float(), K, False)[:, None, :]).sum(-1).to(out.dtype)
            records.correction[b, :, t - lo] = u
            records.key_gate[b, :, t - lo, :K] = k[0, t]
            records.key_gate[b, :, t - lo, K:] = raw_g[0, t]
    return out


class KDARecoverSSMCommitContext:
    """The commit after sampling, for every layer of the context."""

    def __init__(self, layers, spec_query_len, max_num_reqs):
        self.layers = layers
        self.spec_query_len = spec_query_len
        self.max_num_reqs = max_num_reqs
        self.checkpoints = tuple(layer.kv_cache[1] for layer in layers)
        conv = layers[0].kv_cache[0]
        self.conv_history_len = conv.shape[1] - spec_query_len + 1      # stored (slots, state_len, dim)
        dev = conv.device
        self.commit_lens = torch.zeros(max_num_reqs, dtype=torch.int32, device=dev)
        self.final_state_indices = torch.zeros(max_num_reqs, dtype=torch.int32, device=dev)
        self.boundary_state_indices = torch.zeros(max_num_reqs, dtype=torch.int32, device=dev)
        self.boundary_recovery_lens = torch.zeros(max_num_reqs, dtype=torch.int32, device=dev)

    @classmethod
    def create(cls, layers, *, spec_query_len, max_num_reqs, backend="triton"):
        return cls(layers, spec_query_len, max_num_reqs)

    def commit(self, num_accepted_tokens, state_indices, query_start_loc, request_indices=None, block_table=None,
               num_computed_tokens=None, mamba_block_size=None):
        batch = state_indices.shape[0]
        align = block_table is not None
        for i in range(batch):                                   # the commit plan
            src = int(state_indices[i])
            r = int(request_indices[i]) if request_indices is not None else i
            qlen = int(query_start_loc[i + 1]) - int(query_start_loc[i])
            c = min(max(int(num_accepted_tokens[r]), 0), qlen, self.spec_query_len)
            final, bnd, blen = src, NULL, 0
            if align:
                a = int(num_computed_tokens[r])
                fcol = min(max(a + c - 1, 0) // mamba_block_size, block_table.shape[1] - 1)
                final = int(block_table[r, fcol])
                nb = (a // mamba_block_size + 1) * mamba_block_size
                blen = nb - a
                bnd = int(block_table[r, nb // mamba_block_size - 1]) if a + c >= nb else NULL
            valid = src > NULL and c > 0
            self.commit_lens[i] = c if valid else 0
            self.final_state_indices[i] = final if valid else NULL
            self.boundary_state_indices[i] = bnd if valid else NULL
            self.boundary_recovery_lens[i] = blen if valid else 0
        hl = self.conv_history_len
        for layer in self.layers:
            conv, state = layer.kv_cache[0], layer.kv_cache[1]
            rec = layer.recoverssm_records
            H, K = layer.local_num_heads, layer.head_dim
            A = layer.A_log.float().exp()[:, None]
            bias = layer.dt_bias.float().view(H, K)
            lb = layer.gate_lower_bound
            for i in range(batch):
                src, c = int(state_indices[i]), int(self.commit_lens[i])
                final, bnd = int(self.final_state_indices[i]), int(self.boundary_state_indices[i])
                blen = int(self.boundary_recovery_lens[i])
                if src <= NULL or c == 0 or final <= NULL:
                    continue
                # the convolution window: both windows are read before anything is stored
                fin = conv[src, c - 1: c - 1 + hl].clone()
                if align and bnd > NULL:
                    conv[bnd, :hl] = conv[src, blen - 1: blen - 1 + hl].clone()
                conv[final, :hl] = fin
                # the state fold, newest accepted row first
                S0 = state[src].float().clone()
                fd = torch.ones(H, K)
                fc = torch.zeros_like(S0)
                bd = torch.ones(H, K)
                bc = torch.zeros_like(S0)
                for t in range(c - 1, -1, -1):
                    kk = rec.key_gate[i, :, t, :K].float()
                    kn = kk * ((kk * kk).sum(-1, keepdim=True) + 1e-6).rsqrt()
                    d = _decay(rec.key_gate[i, :, t, K:].float(), bias, A, lb)
                    upd = rec.correction[i, :, t][:, :, None] * kn[:, None, :]
                    fc = fc + upd * fd[:, None, :]
                    fd = fd * d
                    if align and t < blen:
                        bc = bc + upd * bd[:, None, :]
                        bd = bd * d
                if align and bnd > NULL:
                    state[bnd] = (S0 * bd[:, None, :] + bc).to(state.dtype)
                state[final] = (S0 * fd[:, None, :] + fc).to(state.dtype)
