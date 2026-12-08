"""K31_SSM_CHECK=1 (test servers only, never production): the KDA states vLLM's RecoverSSM path commits
(--use-replayssm, k31.sh KDA_RECOVER=1), checked inside the running server against per-row state slots that vLLM's
native speculative kernel computes from the same inputs.

Why. With --use-replayssm a decode step keeps one KDA state per request. The verify reads it and writes only small
records; after sampling, a commit kernel rebuilds the state for the accepted rows and, when they reach a 16,384-token
boundary, also the state at that boundary. Without the option the state after every row sits in its own slot and the
accepted one is picked. This check keeps such slots privately for a few layers and compares the two.

How, per checked layer (K31_SSM_CHECK_LAYERS, default 0,46,90: the first, a middle and the last KDA layer, numbered as
in the module names; layers 3, 7, ..., 91 and 92 are full attention):
  - at start-up (the layer's __init__, before the KV cache is sized): a private pool of 1 + requests x rows FP32 state
    slots (132 MiB per layer for 4 requests x 5 rows), private copies of a step's inputs, and the native kernel
    compiled for every batch size on them, so nothing compiles inside a CUDA graph capture;
  - at each verify (kda_recoverssm_verify, the Triton path): the step's checkpoints are copied into slot 0 of each
    request's private slots, the inputs into the private copies, and vLLM's native kernel (fused_recurrent_kda, which
    stores the state after row t in slot t) runs on them. These launches are captured into the decode graphs with
    the verify, so the check also runs under graph replay. The verify's outputs (BF16, before the norm) are compared
    with the native kernel's element by element, on the rows of real requests only;
  - after each step's commit (RecoverSSMState.commit_step): per request with c accepted rows, the committed state
    against private slot c - 1, and the boundary state, when one was written, against the slot of the last row
    before the boundary. c, the final column and the boundary column are worked out here from the sampler's counts
    and the block table, the way vLLM's commit plan does; rows where the commit's own plan disagrees are counted.
Relative difference = |committed - slot| / |slot| (Frobenius, float32). BAD = a state off by more than
K31_SSM_CHECK_TOL (default 2e-6; float32 rounding gives about 1e-7). K31_SSM_CHECK_STRICT=1 stops the server at the
first report with a BAD state or a disagreeing plan row. The comparisons cost a few small launches per step and one
synchronization per report; the private slots come out of the HBM margin (K31_SSM_CHECK_LAYERS=46 for one layer).

Log lines (stderr, prefix "K31 SSMCHECK"; every count is cumulative since start):
  K31 SSMCHECK on: layers 0,46,90; a report every 500 commit steps; tolerance 2e-06[; strict]
  K31 SSMCHECK layer=46: private slots for 4 requests x 5 rows (132 MiB); native kernel compiled for 1..4 requests
  K31 SSMCHECK off: <reason>                 (once: the option is off)
  K31 SSMCHECK NOT RUNNING for layer <l>: <reason>   (a wanted layer could not be set up, or runs the CuTe verify)
  After the first commit step and every K31_SSM_CHECK_EVERY commit steps (default 500), one line per checked layer:
  K31 SSMCHECK step=<s> layer=<l> verifies=<v> skipped=<k> c1=<n>/<mean>/<max> c2=... c3=... c4=... c5=...
      boundary=<n>/<max> oldcol=<n> outdiff=<d>/<n> bad=<n> plan=<n> chain=<m>/<k>
  then one line over all checked layers:
  K31 SSMCHECK TOTAL step=<s> layers=<l,l,l> commits=<n> c=<n1>,<n2>,<n3>,<n4>,<n5> mean=<x> max=<x>
      boundary=<n>/<max> oldcol=<n> outdiff=<d>/<n> bad=<n> plan=<n> chain=<m>/<k> running=<r>/<w> errors=<n>
      verdict=<OK|BAD|NOT-RUNNING>
  (before a TOTAL line whose verdict is NOT-RUNNING: "K31 SSMCHECK NOT RUNNING: <r> of <w> wanted layers checked;
  <reasons>"; reports come at the same cadence also when no layer at all could be set up)
  step = commit steps checked so far; verifies = verify launches of the layer seen on the GPU (eager runs and graph
  replays); skipped = verifies wider than the private slots; cN = commits with N accepted rows (1: every draft
  rejected, 5: all four drafts and the bonus token) / mean / largest relative difference; boundary = boundary states
  checked / largest difference; oldcol = commits whose final state went to another column than the one the step ran
  in (the drafts crossed a 16,384 boundary, the accepted rows did not); outdiff = differing / compared BF16 output
  elements; bad = states above the tolerance; plan = commit-plan rows that disagree with the check's own; errors =
  checks dropped on an exception (each logged once); running = wanted layers being checked / wanted; verdict = BAD
  when bad, plan or chain mismatches are above 0, else NOT-RUNNING when a wanted layer is not being checked (a window
  must count that as a failure: the check did not run), else OK.

The chain (an ordering check: the state each verify reads must be the one the step before committed): right after
sampling, on the main stream and before the commit is launched, the check stores for each committed request a
fingerprint of the state the commit has to produce (its private slot c - 1: 4,096 elements at fixed random positions)
under the block the state goes to, stamped with the step. At the next verify, inside the decode graph, the checkpoint
the verify reads is sampled at the same positions and compared with the stamp of the step before; a mismatch (largest
difference above K31_SSM_CHECK_CHAIN_TOL, default 1e-5, of the largest sampled value; float32 rounding gives ~1e-7)
means the verify read something other than the committed state: a commit not finished yet, or anything writing the
state in between. Blocks whose last stamp is older (a request's first decode step, a state copied to a new block at a
16,384 boundary, a block reused by another request, a load from the KV store) are not compared.
  chain=<mismatches>/<compared> is added to each layer's line and to the TOTAL line; verdict BAD also when mismatches
  are above 0.

Not covered: the CuTe verify (BF16 state), the convolution state (the kernel unit test checks its compaction), prompt
rows.
"""
import inspect
import os
import re
import sys

ON = os.environ.get("K31_SSM_CHECK", "0") == "1"
WANT = sorted({int(v) for v in (os.environ.get("K31_SSM_CHECK_LAYERS") or "0,46,90").split(",") if v.strip()})
EVERY = max(1, int(os.environ.get("K31_SSM_CHECK_EVERY", "500") or 500))
TOL = float(os.environ.get("K31_SSM_CHECK_TOL", "2e-6") or 2e-6)
STRICT = os.environ.get("K31_SSM_CHECK_STRICT", "0") == "1"
CHAIN_TOL = float(os.environ.get("K31_SSM_CHECK_CHAIN_TOL", "1e-5") or 1e-5)
_STEPDEV: list = [None]             # the step stamp (one int64 on the GPU), advanced once per postprocess_state
_IDX = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
_SHADOWS: dict = {}                 # layer index -> _Shadow
_CUR: list = [None]                 # the shadow of the layer whose verify is running
_STEPS = [0]                        # commit steps checked
_ERR = [0]                          # checks dropped on an exception
_ONCE: set = set()
_SETUP: dict = {"off": False, "failed": {}}      # the option off; wanted layer -> why it is not checked


def _log(m: str) -> None:
    sys.stderr.write(f"K31 SSMCHECK {m}\n")
    sys.stderr.flush()


def _once(key, m: str) -> None:
    if key not in _ONCE:
        _ONCE.add(key)
        _log(m)


class _Shadow:
    """One checked layer: the private per-row slots, the private input copies and the counters (all on its GPU)."""

    def __init__(self, idx, layer, native):
        import torch
        rec = layer.recoverssm_records
        reqs, H, q, V = rec.correction.shape                     # [max_num_reqs, heads, rows, V]
        K = layer.head_dim
        dt, dev = rec.key_gate.dtype, rec.correction.device
        self.idx, self.layer, self.native = idx, layer, native
        self.reqs, self.q, self.H, self.K, self.V = reqs, q, H, K, V
        self.dead = False
        self.ctx_ok: dict = {}
        # slot 0 of every request first (pool rows 1 .. reqs, so the checkpoints are copied with one index_select into
        # a contiguous slice), then the slots of rows 1 .. q - 1; row 0 of the pool is a null block
        slots = [[1 + r] + [1 + reqs + r * (q - 1) + (t - 1) for t in range(1, q)] for r in range(reqs)]
        self.slots = torch.tensor(slots, dtype=torch.int32, device=dev)
        self.slots_l = self.slots.long()
        self.pool = torch.zeros((1 + reqs * q, H, V, K), dtype=torch.float32, device=dev)
        n = reqs * q
        self.qb = torch.zeros((1, n, H, K), dtype=dt, device=dev)
        self.kb = torch.zeros((1, n, H, K), dtype=dt, device=dev)
        self.vb = torch.zeros((1, n, H, V), dtype=dt, device=dev)
        self.gb = torch.zeros((1, n, H, K), dtype=dt, device=dev)
        self.bb = torch.zeros((1, n, H), dtype=dt, device=dev)
        self.out = torch.zeros((1, n, H, V), dtype=dt, device=dev)
        self.ones = torch.ones(reqs, dtype=torch.int32, device=dev)
        self.rows = torch.arange(n, dtype=torch.int64, device=dev)
        self.ar = torch.arange(reqs, dtype=torch.int64, device=dev)
        i64 = lambda k: torch.zeros(k, dtype=torch.int64, device=dev)         # noqa: E731
        f64 = lambda k: torch.zeros(k, dtype=torch.float64, device=dev)       # noqa: E731
        self.n, self.sum, self.max = i64(q + 1), f64(q + 1), f64(q + 1)
        self.bn, self.bmax, self.old, self.bad, self.plan = i64(1), f64(1), i64(1), i64(1), i64(1)
        self.cmp = i64(2)                   # output elements compared, differing
        self.calls, self.skip = i64(1), i64(1)
        self.chain = i64(2)                 # checkpoints compared with the previous commit's state, differing
        # the fingerprint's positions: generator and indices on the state's device (the model is built under a default
        # device; a generator elsewhere does not match it)
        g = torch.Generator(device=dev)
        g.manual_seed(1000 + idx)
        self.fp_idx = torch.randperm(H * V * K, generator=g, device=dev)[:4096]
        self.E_fp, self.E_step = None, None     # per state block: the expected fingerprint and its step stamp

    def mib(self) -> float:
        return self.pool.numel() * 4 / 2 ** 20

    def warm(self) -> bool:
        """The native kernel compiled for 1 .. reqs requests on the private buffers (the strides it specializes on
        are those of the private copies, the same at every call)."""
        import torch
        layer = self.layer
        for N in range(1, self.reqs + 1):
            T = N * self.q
            qsl = torch.arange(0, T + 1, self.q, dtype=torch.int32, device=self.pool.device)
            self.native(q=self.qb[:, :T], k=self.kb[:, :T], v=self.vb[:, :T], raw_g=self.gb[:, :T],
                        raw_beta=self.bb[:, :T], A_log=layer.A_log, dt_bias=layer.dt_bias,
                        lower_bound=layer.gate_lower_bound, initial_state=self.pool, cu_seqlens=qsl,
                        ssm_state_indices=self.slots[:N], num_accepted_tokens=self.ones[:N], out=self.out[:, :T])
        self.pool.zero_()
        self.out.zero_()
        return True

    def in_context(self, ctx) -> bool:
        """Whether this layer's state is one of the states the commit context folds (one context per KDA group)."""
        key = id(ctx)
        ok = self.ctx_ok.get(key)
        if ok is None:
            cps = getattr(ctx, "checkpoints", None)
            ok = True if cps is None else any(t.data_ptr() == self.layer.kv_cache[1].data_ptr() for t in cps)
            self.ctx_ok[key] = ok
        return ok


def _attach(layer, native):
    """At a KDA layer's __init__: the private slots for a checked layer that runs the Triton verify."""
    if not getattr(layer, "use_recoverssm", False):
        _SETUP["off"] = True
        _once("off", "off: the KDA layers run without --use-replayssm (KDA_RECOVER=1); nothing to check")
        return None
    m = _IDX.search(getattr(layer, "prefix", "") or "")
    if m is None or int(m.group(1)) not in WANT:
        return None
    idx = int(m.group(1))
    backend = getattr(layer, "recoverssm_backend", None)
    if backend != "triton":
        _SETUP["failed"][idx] = f"runs the {backend} verify, which this check does not cover"
        _once(("backend", idx), f"NOT RUNNING for layer {idx}: it runs the {backend} verify, which this check does "
                                f"not cover")
        return None
    import torch
    # ordinary tensors even if the model is built under inference mode: the counters are updated in place later,
    # also outside it
    with torch.inference_mode(False):
        try:
            sh = _Shadow(idx, layer, native)
        except Exception as ex:                              # noqa: BLE001
            _SETUP["failed"][idx] = f"its private slots failed ({type(ex).__name__}: {str(ex)[:160]})"
            _ERR[0] += 1
            _log(f"NOT RUNNING for layer {idx}: {_SETUP['failed'][idx]}")
            return None
        try:
            warmed = sh.warm()
        except Exception as ex:                              # noqa: BLE001
            warmed = False
            _log(f"layer={idx}: native kernel not compiled at start-up ({type(ex).__name__}: {str(ex)[:160]}); it "
                 f"compiles at first use")
    layer._k31_ssm_shadow = sh
    _SHADOWS[idx] = sh
    _SETUP["failed"].pop(idx, None)
    _log(f"layer={idx}: private slots for {sh.reqs} requests x {sh.q} rows ({sh.mib():.0f} MiB); native kernel "
         + (f"compiled for 1..{sh.reqs} requests" if warmed else "compiles at first use"))
    return sh


def _check_verify(sh, res, q, k, v, raw_g, raw_beta, A_log, dt_bias, lower_bound, checkpoint_state, query_start_loc,
                  state_indices):
    """Inside the verify's launch sequence (captured with it): the native kernel on the private slots, and the
    verify's outputs against the native kernel's on real requests' rows."""
    import torch
    b, T = state_indices.shape[0], q.shape[1]
    if b == 0 or T == 0:
        return
    if b > sh.reqs or T > sh.reqs * sh.q or checkpoint_state.dtype != torch.float32:
        sh.skip.add_(1)
        _once(("skip", sh.idx, b, T), f"layer={sh.idx}: a verify of {b} requests / {T} rows is not checked "
                                      f"(private slots for {sh.reqs} x {sh.q}, state {checkpoint_state.dtype})")
        return
    sh.calls.add_(1)
    torch.index_select(checkpoint_state, 0, state_indices.long().clamp_min(0), out=sh.pool[1:1 + b])
    if sh.E_fp is not None or _chain_buffers(sh, checkpoint_state.shape[0], checkpoint_state.device):
        # the chain: the checkpoint this verify reads against what the previous step's commit had to write
        blk = state_indices.long().clamp_min(0)
        fp = _fingerprint(sh, sh.pool[1:1 + b])
        ref = sh.E_fp[blk]
        valid = (sh.E_step[blk] == _STEPDEV[0]) & (state_indices.long() > 0)
        mis = valid & ((fp - ref).abs().amax(dim=1) > CHAIN_TOL * ref.abs().amax(dim=1).clamp_min(1e-30))
        sh.chain[0] += valid.sum()
        sh.chain[1] += mis.sum()
    sh.qb[:, :T].copy_(q)
    sh.kb[:, :T].copy_(k)
    sh.vb[:, :T].copy_(v)
    sh.gb[:, :T].copy_(raw_g)
    sh.bb[:, :T].copy_(raw_beta)
    sh.native(q=sh.qb[:, :T], k=sh.kb[:, :T], v=sh.vb[:, :T], raw_g=sh.gb[:, :T], raw_beta=sh.bb[:, :T], A_log=A_log,
              dt_bias=dt_bias, lower_bound=lower_bound, initial_state=sh.pool, cu_seqlens=query_start_loc,
              ssm_state_indices=sh.slots[:b], num_accepted_tokens=sh.ones[:b], out=sh.out[:, :T])
    if res.element_size() != 2 or res.shape != sh.out[:, :T].shape:
        return
    # rows of real requests: inside [qsl[0], qsl[b]) and of a request whose state is not the null block
    req = torch.searchsorted(query_start_loc[1:b + 1].long().contiguous(), sh.rows[:T], right=True)
    ok = (req < b) & (state_indices.long() > 0)[req.clamp_max(b - 1)]
    neq = res.view(torch.int16) != sh.out[:, :T].view(torch.int16)
    sh.cmp[1] += (neq & ok.view(1, T, 1, 1)).sum()
    sh.cmp[0] += ok.sum() * (res.shape[2] * res.shape[3])


def _chain_buffers(sh, nblocks, dev) -> bool:
    """The chain's per-block buffers (eagerly, never inside a graph capture) and the step stamp."""
    import torch
    if sh.E_fp is not None and sh.E_fp.shape[0] >= nblocks:
        return True
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        _once(("chaincap", sh.idx), f"layer={sh.idx}: chain buffers not allocated before graph capture; no chain "
                                    f"check in captured steps")
        return False
    with torch.inference_mode(False):
        sh.E_fp = torch.zeros((nblocks, sh.fp_idx.numel()), dtype=torch.float32, device=dev)
        sh.E_step = torch.full((nblocks,), -1, dtype=torch.int64, device=dev)
        if _STEPDEV[0] is None:
            _STEPDEV[0] = torch.zeros(1, dtype=torch.int64, device=dev)
    return True


def _fingerprint(sh, x):
    """Per request: the state's elements at the layer's fixed random positions (float32, [requests, 4096])."""
    return x.reshape(x.shape[0], -1).index_select(1, sh.fp_idx)


def _norm(x):
    """Per request: the Frobenius norm of its [heads, V, K] state (float32)."""
    import torch
    return torch.linalg.vector_norm(x, dim=(1, 2, 3))


def _plan(md, num_sampled, sh):
    """Per spec request of the step: accepted count c, live, final block, boundary block, rows to the boundary (as
    vLLM's commit plan works them out, from the sampler's counts and the block table)."""
    import torch
    commit = md.recoverssm_commit
    n = int(getattr(md, "num_spec_decodes", 0) or 0)
    dev = commit.state_indices.device
    src = commit.state_indices[:n, 0].long()
    req = commit.request_indices[:n].long() if commit.request_indices is not None else torch.arange(n, device=dev)
    qsl = commit.query_start_loc[: n + 1].long()
    qlen = qsl[1:] - qsl[:-1]
    al = commit.align
    c = torch.minimum(num_sampled.long()[req].clamp_min(0), qlen).clamp_max(sh.q)
    zero = torch.zeros_like(src)
    fin, bnd, blen = src, zero, zero
    if al is not None:
        bs = al.block_size
        a = al.num_computed_tokens.long()[req]
        width = al.block_table.shape[1]
        fin = al.block_table[req, ((a + c - 1).clamp_min(0) // bs).clamp_max(width - 1)].long()
        nb = (a // bs + 1) * bs
        blen = nb - a
        reach = a + c >= nb
        bnd = torch.where(reach, al.block_table[req, (nb // bs - 1).clamp_max(width - 1)].long(), zero)
    live = (c > 0) & (src > 0)
    return n, src, c, live, fin, bnd, blen


def _expect(md, num_sampled) -> None:
    """Right after sampling, on the main stream, before the commit is launched: per committed request the fingerprint
    of private slot c - 1 (the state the commit has to write) under its final block, stamped with the next step."""
    import torch
    commit, ctx = getattr(md, "recoverssm_commit", None), getattr(md, "recoverssm_context", None)
    n = int(getattr(md, "num_spec_decodes", 0) or 0)
    if commit is None or ctx is None or n == 0 or _STEPDEV[0] is None:
        return
    for sh in _SHADOWS.values():
        if sh.dead or sh.E_fp is None or n > sh.reqs or not sh.in_context(ctx):
            continue
        n_, src, c, live, fin, bnd, blen = _plan(md, num_sampled, sh)
        want = sh.pool.index_select(0, sh.slots_l[sh.ar[:n], (c - 1).clamp(0, sh.q - 1)])
        fp = _fingerprint(sh, want)
        blk = torch.where(live, fin, torch.zeros_like(fin)).clamp(0, sh.E_fp.shape[0] - 1)
        keep = sh.E_fp.index_select(0, blk)
        kstep = sh.E_step.index_select(0, blk)
        sh.E_fp.index_copy_(0, blk, torch.where(live.view(-1, 1), fp, keep))
        sh.E_step.index_copy_(0, blk, torch.where(live, (_STEPDEV[0] + 1).expand_as(kstep), kstep))


def _tick() -> None:
    if _STEPDEV[0] is not None:
        _STEPDEV[0].add_(1)


def _compare(md, num_sampled) -> None:
    """After a step's commit: the committed states against the private slots. The accepted count, the final column
    and the boundary column are worked out here from the sampler's counts and the block table, not taken from the
    commit's own plan; the plan's rows are compared with them."""
    import torch
    commit, ctx = getattr(md, "recoverssm_commit", None), getattr(md, "recoverssm_context", None)
    n = int(getattr(md, "num_spec_decodes", 0) or 0)
    if commit is None or ctx is None or n == 0:
        return
    dev = commit.state_indices.device
    src = commit.state_indices[:n, 0].long()
    req = commit.request_indices[:n].long() if commit.request_indices is not None else torch.arange(n, device=dev)
    qsl = commit.query_start_loc[: n + 1].long()
    qlen = qsl[1:] - qsl[:-1]
    al = commit.align
    for sh in _SHADOWS.values():
        if sh.dead or n > sh.reqs or not sh.in_context(ctx):
            continue
        c = torch.minimum(num_sampled.long()[req].clamp_min(0), qlen).clamp_max(sh.q)
        zero = torch.zeros_like(src)
        fin, bnd, blen = src, zero, zero
        if al is not None:
            bs = al.block_size
            a = al.num_computed_tokens.long()[req]
            width = al.block_table.shape[1]
            fin = al.block_table[req, ((a + c - 1).clamp_min(0) // bs).clamp_max(width - 1)].long()
            nb = (a // bs + 1) * bs
            blen = nb - a
            reach = a + c >= nb
            bnd = torch.where(reach, al.block_table[req, (nb // bs - 1).clamp_max(width - 1)].long(), zero)
        live = (c > 0) & (src > 0)
        plan_off = ((ctx.commit_lens[:n].long() != torch.where(live, c, zero))
                    | (live & (ctx.final_state_indices[:n].long() != fin))
                    | (live & (ctx.boundary_state_indices[:n].long() != bnd)))
        sh.plan += plan_off.sum()
        state = sh.layer.kv_cache[1]
        ar = sh.ar[:n]
        # final states: committed column against private slot c - 1
        got = state.index_select(0, fin.clamp_min(0)).float()
        want = sh.pool.index_select(0, sh.slots_l[ar, (c - 1).clamp(0, sh.q - 1)])
        got.sub_(want)
        rel = _norm(got) / _norm(want).clamp_min(1e-30)
        del got, want
        rel = torch.where(live, rel, torch.zeros_like(rel)).double()
        sh.n.index_add_(0, c, live.long())
        sh.sum.index_add_(0, c, rel)
        sh.max.scatter_reduce_(0, c, rel, reduce="amax")
        sh.bad += (rel > TOL).sum()
        sh.old += (live & (fin != src)).sum()
        # boundary states: the boundary's column against the slot of the last row before the boundary
        bl = live & (bnd > 0)
        got = state.index_select(0, bnd.clamp_min(0)).float()
        want = sh.pool.index_select(0, sh.slots_l[ar, (blen - 1).clamp(0, sh.q - 1)])
        got.sub_(want)
        relb = _norm(got) / _norm(want).clamp_min(1e-30)
        del got, want
        relb = torch.where(bl, relb, torch.zeros_like(relb)).double()
        sh.bn += bl.sum()
        torch.maximum(sh.bmax, relb.max().view(1), out=sh.bmax)
        sh.bad += (relb > TOL).sum()


def _report() -> None:
    """One line per checked layer and the TOTAL line (one synchronization)."""
    q = max((sh.q for sh in _SHADOWS.values()), default=5)
    tn, ts, tmax = [0] * (q + 1), 0.0, 0.0
    tb, tbmax, told, tbad, tplan, td, tc = 0, 0.0, 0, 0, 0, 0, 0
    tchm, tchc = 0, 0
    for idx in sorted(_SHADOWS):
        sh = _SHADOWS[idx]
        n, s, mx = sh.n.tolist(), sh.sum.tolist(), sh.max.tolist()
        cmp = sh.cmp.tolist()
        bn, bmax, old = int(sh.bn.item()), float(sh.bmax.item()), int(sh.old.item())
        bad, plan = int(sh.bad.item()), int(sh.plan.item())
        ch = sh.chain.tolist()
        per = " ".join(f"c{c}={n[c]}/{s[c] / max(n[c], 1):.2e}/{mx[c]:.2e}" for c in range(1, sh.q + 1))
        _log(f"step={_STEPS[0]} layer={idx} verifies={int(sh.calls.item())} skipped={int(sh.skip.item())} {per} "
             f"boundary={bn}/{bmax:.2e} oldcol={old} outdiff={cmp[1]}/{cmp[0]} bad={bad} plan={plan} "
             f"chain={ch[1]}/{ch[0]}")
        for c in range(1, sh.q + 1):
            tn[c] += n[c]
            ts += s[c]
            tmax = max(tmax, mx[c])
        tb, tbmax, told, tbad, tplan = tb + bn, max(tbmax, bmax), told + old, tbad + bad, tplan + plan
        td, tc = td + cmp[1], tc + cmp[0]
        tchm, tchc = tchm + ch[1], tchc + ch[0]
    commits = sum(tn)
    running = [i for i in sorted(_SHADOWS) if not _SHADOWS[i].dead]
    verdict = "BAD" if tbad or tplan or tchm else ("OK" if len(running) == len(WANT) else "NOT-RUNNING")
    if verdict == "NOT-RUNNING":
        why = ["the option is off"] if _SETUP["off"] else []
        why += [f"layer {i}: {r}" for i, r in sorted(_SETUP["failed"].items())]
        why += [f"layer {i}: dropped after an error" for i in sorted(_SHADOWS) if _SHADOWS[i].dead]
        why += [f"layer {i}: never set up (not a KDA layer?)" for i in WANT
                if i not in _SHADOWS and i not in _SETUP["failed"] and not _SETUP["off"]]
        _log(f"NOT RUNNING: {len(running)} of {len(WANT)} wanted layers checked; " + "; ".join(why))
    _log(f"TOTAL step={_STEPS[0]} layers={','.join(str(i) for i in sorted(_SHADOWS))} commits={commits} "
         f"c={','.join(str(x) for x in tn[1:])} mean={ts / max(commits, 1):.2e} max={tmax:.2e} "
         f"boundary={tb}/{tbmax:.2e} "
         f"oldcol={told} outdiff={td}/{tc} bad={tbad} plan={tplan} chain={tchm}/{tchc} "
         f"running={len(running)}/{len(WANT)} errors={_ERR[0]} verdict={verdict}")
    if STRICT and verdict != "OK":
        raise RuntimeError(f"K31_SSM_CHECK_STRICT: verdict {verdict}: {tbad} committed states off by more than "
                           f"{TOL:g}, {tplan} plan rows that disagree, {tchm} checkpoints that were not the committed "
                           f"state, {len(running)} of {len(WANT)} wanted layers checked")


def patch_kda(module) -> None:
    """vllm.models.kimi_k3.nvidia.kda: the private slots at each checked layer's __init__, and the native kernel
    beside the Triton verify."""
    cls = getattr(module, "KimiK3DeltaAttention", None)
    if cls is None or getattr(cls, "_k31_ssmcheck", False):
        return
    if not hasattr(cls, "_recoverssm_verify") or not hasattr(module, "kda_recoverssm_verify"):
        _once("absent", "off: this vLLM has no RecoverSSM verify path")
        return
    from vllm.models.kimi_k3.nvidia.ops.third_party.kda import fused_recurrent_kda
    orig_init, orig_method, orig_fn = cls.__init__, cls._recoverssm_verify, module.kda_recoverssm_verify
    sig = inspect.signature(orig_fn)
    names = ("q", "k", "v", "raw_g", "raw_beta", "A_log", "dt_bias", "lower_bound", "checkpoint_state",
             "query_start_loc", "state_indices")

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        try:
            _attach(self, fused_recurrent_kda)
        except Exception as ex:                              # noqa: BLE001
            _ERR[0] += 1
            _once(("attach", type(ex).__name__), f"a layer's private slots failed ({type(ex).__name__}: "
                                                 f"{str(ex)[:200]}); that layer is not checked")

    def _recoverssm_verify(self, *a, **kw):
        _CUR[0] = getattr(self, "_k31_ssm_shadow", None)
        try:
            return orig_method(self, *a, **kw)
        finally:
            _CUR[0] = None

    def kda_recoverssm_verify(*a, **kw):
        res = orig_fn(*a, **kw)
        sh = _CUR[0]
        if sh is not None and not sh.dead:
            try:
                args = sig.bind(*a, **kw).arguments
                _check_verify(sh, res, **{n_: args[n_] for n_ in names})
            except Exception as ex:                          # noqa: BLE001
                sh.dead = True
                _ERR[0] += 1
                _log(f"layer={sh.idx}: check dropped at a verify ({type(ex).__name__}: {str(ex)[:200]})")
        return res

    for f, o in ((__init__, orig_init), (_recoverssm_verify, orig_method), (kda_recoverssm_verify, orig_fn)):
        f.__wrapped__, f.__doc__, f.__name__ = o, o.__doc__, o.__name__
    cls.__init__ = __init__
    cls._recoverssm_verify = _recoverssm_verify
    module.kda_recoverssm_verify = kda_recoverssm_verify
    cls._k31_ssmcheck = True
    _log(f"on: layers {','.join(str(i) for i in WANT)}; a report every {EVERY} commit steps; tolerance {TOL:g}"
         + ("; strict" if STRICT else ""))


def patch_state(module) -> None:
    """vllm.v1.worker.gpu.model_states.recoverssm: the comparison after each step's commit."""
    cls = getattr(module, "RecoverSSMState", None)
    if cls is None or getattr(cls, "_k31_ssmcheck", False):
        return
    orig = cls.commit_step

    def commit_step(self, num_sampled, idx_mapping, *, state_indices, num_accepted_tokens):
        step = self._step
        out = orig(self, num_sampled, idx_mapping, state_indices=state_indices, num_accepted_tokens=num_accepted_tokens)
        if step is None or isinstance(num_sampled, int):
            return out
        try:
            for md in step:
                _compare(md, num_sampled)
        except Exception as ex:                              # noqa: BLE001
            _ERR[0] += 1
            _once(("compare", type(ex).__name__), f"a commit check failed ({type(ex).__name__}: {str(ex)[:200]})")
            return out
        # reports also when no layer could be set up: a check that is not running says so (verdict NOT-RUNNING)
        _STEPS[0] += 1
        if _STEPS[0] == 1 or _STEPS[0] % EVERY == 0:
            _report()
        return out

    commit_step.__wrapped__, commit_step.__doc__ = orig, orig.__doc__
    cls.commit_step = commit_step
    cls._k31_ssmcheck = True


def patch_model_state(module) -> None:
    """vllm.v1.worker.gpu.model_states.mamba_hybrid: the chain's expectations right after sampling, on the main stream,
    before postprocess_state launches the commit, and the step stamp."""
    cls = getattr(module, "MambaHybridModelState", None)
    if cls is None or getattr(cls, "_k31_ssmcheck", False):
        return
    orig = cls.postprocess_state

    def postprocess_state(self, idx_mapping, num_sampled, num_computed_tokens=None):
        import torch
        rec = getattr(self, "recoverssm", None)
        if rec is not None and _SHADOWS and not torch.cuda.is_current_stream_capturing():
            try:
                step = getattr(rec, "_step", None)
                if step is not None and not isinstance(num_sampled, int):
                    for md in step:
                        _expect(md, num_sampled)
                _tick()
            except Exception as ex:                          # noqa: BLE001
                _ERR[0] += 1
                _once(("expect", type(ex).__name__), f"a chain expectation failed ({type(ex).__name__}: "
                                                     f"{str(ex)[:200]})")
        return orig(self, idx_mapping, num_sampled, num_computed_tokens)

    postprocess_state.__wrapped__, postprocess_state.__doc__ = orig, orig.__doc__
    cls.postprocess_state = postprocess_state
    cls._k31_ssmcheck = True


def patches() -> dict:
    """Module name -> patch, for hook.py's import hook (K31_SSM_CHECK=1 only)."""
    return {"vllm.models.kimi_k3.nvidia.kda": patch_kda,
            "vllm.v1.worker.gpu.model_states.recoverssm": patch_state,
            "vllm.v1.worker.gpu.model_states.mamba_hybrid": patch_model_state} if ON else {}
