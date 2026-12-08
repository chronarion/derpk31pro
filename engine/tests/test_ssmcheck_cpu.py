"""CPU checks of k31_engine/ssmcheck.py (K31_SSM_CHECK=1: the in-server check of the KDA states --use-replayssm
commits), its own logic only: a fake KDA layer runs the verify and the commit through the plain-torch stand-ins
(recoverssm_standins.py, which describe vLLM's kernels; they are not vLLM's kernels) with random accepted counts, in
prefix-cache mode with a block size of 64 so the requests cross block boundaries.
  clean     differences at float32 rounding, no BAD state, no disagreeing plan row, every accepted count 1..5 seen,
            boundary states checked, commits into the old column counted, the report lines in the documented format
  short     a commit that folds one accepted row too few: BAD states and disagreeing plan rows reported
  boundary  a boundary state that is not written: BAD reported
  device    the slot setup under a default device that is not the state's (the server builds the model under the
            GPU as default device; "meta" stands in for it here): every buffer, generator and index of the setup
            lands on the state's device and the layer is checked
  notrun    a check that cannot run says so: a wanted layer whose setup fails, the option off, a layer dropped after
            an error: a "NOT RUNNING" line and TOTAL lines with running=<r>/<w> and verdict=NOT-RUNNING at the usual
            cadence, never silence
  padded    a verify with a padded request (null state, no rows) and padded token rows holding stale outputs: only
            the real requests' rows are compared
  chain     the ordering check: with the expectations set right after sampling (as the server's postprocess_state
            wrapper does) and the commit in place before the next verify, every compared checkpoint matches; a run
            whose commits land after the next verify (a commit left running into the next step) shows chain mismatches
  off       a layer without the option, one that runs the CuTe verify, one not in K31_SSM_CHECK_LAYERS: no slots
  wiring    in the image (a subprocess each): hook.py without K31_SSM_CHECK registers nothing of the check; with it,
            the two vLLM modules' patches chain after the hook's own and apply to the image's real classes
   python3 -I test_ssmcheck_cpu.py [sections]
"""
import io
import os
import re
import subprocess
import sys
import types

os.environ["K31_SSM_CHECK"] = "1"
os.environ["K31_SSM_CHECK_LAYERS"] = "5"
os.environ["K31_SSM_CHECK_EVERY"] = "100000"
HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, ENGINE)

import torch                                                    # noqa: E402

import recoverssm_standins as rs                                # noqa: E402

# the check imports vLLM's native kernel by this name: hand it the stand-in (fake parents, so vLLM is not imported here)
_fake = types.ModuleType("vllm.models.kimi_k3.nvidia.ops.third_party.kda")
_fake.fused_recurrent_kda = rs.fused_recurrent_kda
for _n in ("vllm", "vllm.models", "vllm.models.kimi_k3", "vllm.models.kimi_k3.nvidia", "vllm.models.kimi_k3.nvidia.ops",
           "vllm.models.kimi_k3.nvidia.ops.third_party"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
sys.modules["vllm.models.kimi_k3.nvidia.ops.third_party.kda"] = _fake

from k31_engine import ssmcheck as sc                           # noqa: E402

H, K, W, Q, BS = 4, 128, 4, 5, 64
DIM = 3 * H * K
FAIL = []
ACC_P = torch.tensor([0.335, 0.233, 0.166, 0.086, 0.180])      # P(accepted rows = 1..5) at the measured rates
SECTIONS = sys.argv[1:] or ["clean", "short", "boundary", "chain", "device", "notrun", "padded", "off", "wiring"]
torch.manual_seed(3)


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        FAIL.append(name)


class Layer:
    """The parts of KimiK3DeltaAttention the check and the commit read."""

    def __init__(self, slots, reqs, idx=5, use=True, backend="triton"):
        self.prefix = f"language_model.model.layers.{idx}.self_attn"
        self.use_recoverssm = use
        self.recoverssm_backend = backend if use else None
        self.spec_query_len = Q
        self.local_num_heads, self.head_dim, self.gate_lower_bound = H, K, -5.0
        self.kv_cache = (torch.zeros(slots, W - 1 + Q - 1, DIM, dtype=torch.bfloat16),
                         torch.zeros(slots, H, K, K, dtype=torch.float32))
        self.recoverssm_records = rs.KDARecoverSSMRecords.allocate(reqs, H, Q, K, torch.bfloat16, "cpu")
        self.A_log = torch.empty(H).uniform_(-1, 1)
        self.dt_bias = torch.randn(H * K)
        self.conv_w = torch.randn(DIM, W) * 0.5

    def _recoverssm_verify(self, x, g, b, qsl, slot0, ones, out=None):
        qkv = rs.causal_conv1d_update(x, self.kv_cache[0].transpose(-1, -2), self.conv_w, None, activation="silu",
                                      conv_state_indices=slot0, num_accepted_tokens=ones, query_start_loc=qsl,
                                      max_query_len=Q, out=torch.empty_like(x))
        q, k, v = (t.reshape(1, x.shape[0], H, K) for t in qkv.split(H * K, dim=-1))
        if out is None:
            out = torch.empty(1, x.shape[0], H, K, dtype=torch.bfloat16)
        return MOD.kda_recoverssm_verify(q=q, k=k, v=v, raw_g=g, raw_beta=b, A_log=self.A_log, dt_bias=self.dt_bias,
                                         lower_bound=-5.0, checkpoint_state=self.kv_cache[1],
                                         records=self.recoverssm_records, query_start_loc=qsl, state_indices=slot0,
                                         spec_query_len=Q, out=out)


MOD = types.SimpleNamespace(KimiK3DeltaAttention=Layer, kda_recoverssm_verify=rs.kda_recoverssm_verify)


class Meta:
    """KimiK3KDAMetadata's RecoverSSM part, as in the image: commit_recoverssm_state runs the context's commit."""

    def __init__(self, commit, ctx, n):
        self.recoverssm_commit, self.recoverssm_context, self.num_spec_decodes = commit, ctx, n

    def commit_recoverssm_state(self, num_accepted):
        cm, al = self.recoverssm_commit, self.recoverssm_commit.align
        self.recoverssm_context.commit(num_accepted, cm.state_indices[: self.num_spec_decodes, 0],
                                       cm.query_start_loc[: self.num_spec_decodes + 1],
                                       request_indices=cm.request_indices,
                                       block_table=al.block_table if al is not None else None,
                                       num_computed_tokens=al.num_computed_tokens if al is not None else None,
                                       mamba_block_size=al.block_size if al is not None else None)


class State:
    """RecoverSSMState, as in the image (without the column update kernel after the commit)."""

    def __init__(self):
        self._step = None

    def commit_step(self, num_sampled, idx_mapping, *, state_indices, num_accepted_tokens):
        step, self._step = self._step, None
        if isinstance(num_sampled, int) or step is None:
            return
        for md in step:
            md.commit_recoverssm_state(num_sampled)


SMOD = types.SimpleNamespace(RecoverSSMState=State)
_err = io.StringIO()
_stderr, sys.stderr = sys.stderr, _err             # the check's lines, kept for the format checks
sc.patch_kda(MOD)
sc.patch_state(SMOD)
sys.stderr = _stderr


def reset():
    sc._SHADOWS.clear()
    sc._STEPS[0] = 0
    sc._ERR[0] = 0
    sc._STEPDEV[0] = None
    sc._SETUP["off"] = False
    sc._SETUP["failed"].clear()
    sc._ONCE.clear()


def run(steps, sabotage=None):
    reset()
    reqs = 2
    layer = Layer(16, reqs)
    ctx = rs.KDARecoverSSMCommitContext.create([layer], spec_query_len=Q, max_num_reqs=reqs)
    if sabotage == "short":                       # a commit that folds one accepted row too few
        orig = ctx.commit

        def commit(acc, *a, **kw):
            return orig((acc - 1).clamp_min(1), *a, **kw)
        ctx.commit = commit
    table = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15, 15]], dtype=torch.int32)
    computed = torch.tensor([BS - 40, 2 * BS - 23], dtype=torch.int32)      # both cross a boundary within the run
    col = (computed - 1) // BS
    st = State()
    gen = torch.Generator().manual_seed(1)
    ones = torch.ones(reqs, dtype=torch.int32)
    qsl = torch.tensor([0, Q, 2 * Q], dtype=torch.int32)
    pending = None                                   # sabotage "late": the previous step's commit, not applied yet
    for _ in range(steps):
        new = (computed + Q - 1) // BS                           # the state copied to the next column before a step
        for r in range(reqs):                                    # whose rows reach into it (align mode)
            if int(new[r]) != int(col[r]):
                for kv in layer.kv_cache:
                    kv[table[r, new[r]]] = kv[table[r, col[r]]]
        col = new.clone()
        slot0 = torch.stack([table[r, col[r]] for r in range(reqs)]).to(torch.int32)
        x = torch.randn(reqs * Q, DIM).to(torch.bfloat16)
        g = (torch.randn(1, reqs * Q, H, K) * 1.5).to(torch.bfloat16)
        b = (torch.randn(1, reqs * Q, H) * 1.5).to(torch.bfloat16)
        layer._recoverssm_verify(x, g, b, qsl, slot0, ones)
        if pending is not None:                      # "late": last step's commit lands only now, after this verify
            st._step = (pending[0],)
            st.commit_step(pending[1], None, state_indices=None, num_accepted_tokens=None)
            pending = None
        acc = (torch.multinomial(ACC_P, reqs, True, generator=gen) + 1).int()
        al = types.SimpleNamespace(block_table=table, num_computed_tokens=computed.clone(), block_size=BS)
        cm = types.SimpleNamespace(state_indices=slot0.view(reqs, 1), query_start_loc=qsl, request_indices=None,
                                   align=al)
        md = Meta(cm, ctx, reqs)
        st._step = (md,)
        sc._expect(md, acc)                          # the server's postprocess_state wrapper, before the commit
        sc._tick()
        if sabotage == "boundary":                 # the boundary state is not written
            keep = layer.kv_cache[1].clone()
            st.commit_step(acc, None, state_indices=None, num_accepted_tokens=None)
            for r in range(reqs):
                nb = (int(computed[r]) // BS + 1) * BS
                if int(computed[r]) + int(acc[r]) > nb:           # crossed (not merely reached): put the old bytes back
                    b_slot = int(table[r, nb // BS - 1])
                    layer.kv_cache[1][b_slot] = keep[b_slot]
            sc._compare(md, acc)                   # the check ran inside commit_step, before the sabotage: again
        elif sabotage == "late":
            pending = (md, acc)
        else:
            st.commit_step(acc, None, state_indices=None, num_accepted_tokens=None)
        computed = computed + acc
        col = (computed - 1) // BS
    return layer, sc._SHADOWS[5]


def report_lines():
    buf = io.StringIO()
    old, sys.stderr = sys.stderr, buf
    try:
        sc._report()
    finally:
        sys.stderr = old
    print(buf.getvalue(), end="")
    return buf.getvalue().splitlines()


if "clean" in SECTIONS:
    layer, sh = run(120)
    n = sh.n.tolist()
    mx = float(sh.max.max())
    check("clean: 240 commits checked over every accepted count 1..5, no BAD state, no plan row off",
          int(sh.bad.item()) == 0 and int(sh.plan.item()) == 0 and sum(n[1:]) == 240 and all(x > 0 for x in n[1:]),
          f"(commits {n[1:]}, BAD {int(sh.bad.item())}, plan {int(sh.plan.item())})")
    check("clean: largest difference at float32 rounding (under 2e-6)", 0 < mx < 2e-6, f"({mx:.1e})")
    check("clean: boundary states checked (at least 2) and commits into the old column counted",
          int(sh.bn.item()) >= 2 and int(sh.old.item()) >= 1,
          f"(boundary {int(sh.bn.item())}, max {float(sh.bmax.item()):.1e}; old column {int(sh.old.item())})")
    check("clean: every verify ran the native kernel beside it",
          int(sh.calls.item()) == 120 and int(sh.skip.item()) == 0,
          f"(verifies {int(sh.calls.item())}, skipped {int(sh.skip.item())})")
    c0, c1 = sh.cmp.tolist()
    check("clean: outputs compared on every row; under 1% of BF16 elements differ (different kernels' rounding)",
          c0 == 120 * 2 * Q * H * K and c1 <= 0.01 * c0, f"({c1} of {c0})")
    lines = report_lines()
    pat_layer = re.compile(r"^K31 SSMCHECK step=\d+ layer=5 verifies=\d+ skipped=\d+ "
                           r"(c[1-5]=\d+/[0-9.e+-]+/[0-9.e+-]+ ){5}"
                           r"boundary=\d+/[0-9.e+-]+ oldcol=\d+ outdiff=\d+/\d+ bad=\d+ plan=\d+ chain=\d+/\d+$")
    pat_total = re.compile(r"^K31 SSMCHECK TOTAL step=\d+ layers=5 commits=240 c=\d+,\d+,\d+,\d+,\d+ mean=[0-9.e+-]+ "
                           r"max=[0-9.e+-]+ boundary=\d+/[0-9.e+-]+ oldcol=\d+ outdiff=\d+/\d+ bad=0 plan=0 "
                           r"chain=0/\d+ running=1/1 errors=0 verdict=OK$")
    check("clean: the report lines have the documented format", len(lines) == 2 and bool(pat_layer.match(lines[0]))
          and bool(pat_total.match(lines[1])))
    on = [x for x in _err.getvalue().splitlines() if x.startswith("K31 SSMCHECK on:")]
    check("clean: the start line",
          on == ["K31 SSMCHECK on: layers 5; a report every 100000 commit steps; tolerance 2e-06"],
          f"({on})")

if "short" in SECTIONS:
    layer, sh = run(120, "short")
    check("short: a commit that folds one row too few is reported (BAD states and plan rows)",
          int(sh.bad.item()) > 0 and int(sh.plan.item()) > 0,
          f"(BAD {int(sh.bad.item())}, plan rows {int(sh.plan.item())})")
    lines = report_lines()
    check("short: the TOTAL line says BAD", bool(lines) and lines[-1].endswith("verdict=BAD"))

if "boundary" in SECTIONS:
    layer, sh = run(120, "boundary")
    check("boundary: a boundary state that is not written is reported", int(sh.bad.item()) > 0,
          f"(BAD {int(sh.bad.item())}, plan rows {int(sh.plan.item())})")

if "chain" in SECTIONS:
    layer, sh = run(120)
    ch = sh.chain.tolist()
    check("chain: commits in place before the next verify: every compared checkpoint is the committed state",
          ch[0] > 100 and ch[1] == 0, f"(compared {ch[0]}, mismatches {ch[1]})")
    lines = report_lines()
    tot = [x for x in lines if " TOTAL " in x]
    check("chain: the field in the layer and TOTAL lines", any(re.search(r" chain=0/\d+$", x) for x in lines)
          and bool(tot) and re.search(r" chain=0/\d+ running=1/1 errors=0 verdict=OK$", tot[-1]) is not None,
          f"({tot[-1:]})")
    layer, sh = run(120, sabotage="late")
    ch = sh.chain.tolist()
    lines = report_lines()
    tot = [x for x in lines if " TOTAL " in x]
    check("chain: commits landing after the next verify (a commit left running into the next step) are caught",
          ch[1] > 0 and bool(tot) and tot[-1].endswith("verdict=BAD"), f"(compared {ch[0]}, mismatches {ch[1]})")
    layer, sh = run(120, sabotage="short")
    ch = sh.chain.tolist()
    check("chain: a commit that folds a row too few also breaks the chain", ch[1] > 0,
          f"(compared {ch[0]}, mismatches {ch[1]})")


if "device" in SECTIONS:
    reset()
    layer = Layer(16, 2)                              # the layer's own tensors on the CPU (the state's device here)
    # torch on the CPU does not check a generator's device against the default device as CUDA does ("Expected a
    # 'cuda' device type for generator but found 'cpu'"): the random factories check it here the same way
    real_rand = {n: getattr(torch, n) for n in ("randperm", "rand", "randn", "randint")}

    def strict(name):
        def f(*a, generator=None, device=None, **kw):
            if generator is not None:
                want = torch.device(device) if device is not None else torch.empty(0).device
                if generator.device.type != want.type:
                    raise RuntimeError(f"Expected a '{want.type}' device type for generator but found "
                                       f"'{generator.device.type}'")
            return real_rand[name](*a, generator=generator, device=device, **kw)
        return f
    old_code = None
    try:
        for n_ in real_rand:
            setattr(torch, n_, strict(n_))
        try:                                          # the setup's old form fails the emulated check
            with torch.device("meta"):
                torch.randperm(8, generator=torch.Generator(device="cpu"))
            old_code = "passes"
        except RuntimeError:
            old_code = "fails"
        buf = io.StringIO()
        old, sys.stderr = sys.stderr, buf
        try:
            with torch.device("meta"):                # the server's model is built under its GPU as default device
                sh = sc._attach(layer, rs.fused_recurrent_kda)
        finally:
            sys.stderr = old
    finally:
        for n_, f_ in real_rand.items():
            setattr(torch, n_, f_)
    check("device: the emulated GPU generator check rejects a generator elsewhere than the numbers (the setup's old "
          "form)", old_code == "fails", f"({old_code})")
    devs = {k: str(v.device) for k, v in vars(sh).items() if isinstance(v, torch.Tensor)} if sh is not None else {}
    check("device: the slot setup under another default device sets the layer up, every tensor on the state's device",
          sh is not None and devs and set(devs.values()) == {"cpu"} and sh.fp_idx.numel() == 4096
          and sh.fp_idx.unique().numel() == 4096 and "NOT RUNNING" not in buf.getvalue(),
          f"({devs if sh is not None else buf.getvalue().strip()[:300]})")


if "notrun" in SECTIONS:
    def total_after_one_commit(layer):
        """one verify + commit step through the patched classes, then the report lines"""
        st = State()
        ctx = rs.KDARecoverSSMCommitContext.create([layer], spec_query_len=Q, max_num_reqs=2)
        slot0 = torch.tensor([1, 9], dtype=torch.int32)
        qsl = torch.tensor([0, Q, 2 * Q], dtype=torch.int32)
        x = torch.randn(2 * Q, DIM).to(torch.bfloat16)
        g = torch.randn(1, 2 * Q, H, K).to(torch.bfloat16)
        b = torch.randn(1, 2 * Q, H).to(torch.bfloat16)
        layer._recoverssm_verify(x, g, b, qsl, slot0, torch.ones(2, dtype=torch.int32))
        cm = types.SimpleNamespace(state_indices=slot0.view(2, 1), query_start_loc=qsl, request_indices=None,
                                   align=None)
        st._step = (Meta(cm, ctx, 2),)
        buf = io.StringIO()
        old, sys.stderr = sys.stderr, buf
        try:
            st.commit_step(torch.tensor([2, 3], dtype=torch.int32), None, state_indices=None, num_accepted_tokens=None)
        finally:
            sys.stderr = old
        return buf.getvalue().splitlines()

    reset()
    real = sc._Shadow

    class Broken:
        def __init__(self, *a, **kw):
            raise RuntimeError("Expected a 'cuda' device type for generator but found 'cpu' (stand-in)")
    sc._Shadow = Broken
    buf = io.StringIO()
    old, sys.stderr = sys.stderr, buf
    try:
        layer = Layer(16, 2)
    finally:
        sys.stderr, sc._Shadow = old, real
    lines = total_after_one_commit(layer)
    tot = [x for x in lines if " TOTAL " in x]
    check("notrun: a wanted layer whose setup fails: a NOT RUNNING line at the setup and at the report, and the TOTAL "
          "line says NOT-RUNNING", "NOT RUNNING for layer 5: its private slots failed" in buf.getvalue()
          and any(x.startswith("K31 SSMCHECK NOT RUNNING: 0 of 1 wanted layers checked; layer 5: its private slots "
                               "failed") for x in lines)
          and bool(tot) and tot[-1].endswith("running=0/1 errors=1 verdict=NOT-RUNNING"), f"({lines[-2:]})")
    reset()
    buf = io.StringIO()
    old, sys.stderr = sys.stderr, buf
    try:
        layer = Layer(16, 2, use=False)
    finally:
        sys.stderr = old
    lines = total_after_one_commit(Layer(16, 2, idx=7))          # a commit still happens (another, unchecked layer)
    check("notrun: the option off: the TOTAL line says NOT-RUNNING (the option is off)",
          any("NOT RUNNING: 0 of 1 wanted layers checked; the option is off" in x for x in lines)
          and lines[-1].endswith("verdict=NOT-RUNNING"), f"({lines[-2:]})")
    reset()
    layer = Layer(16, 2)
    sc._SHADOWS[5].dead = True
    lines = total_after_one_commit(layer)
    check("notrun: a layer dropped after an error: NOT-RUNNING",
          any("layer 5: dropped after an error" in x for x in lines) and lines[-1].endswith("verdict=NOT-RUNNING"),
          f"({lines[-2:]})")


if "padded" in SECTIONS:
    reset()
    layer = Layer(16, 3)
    sh = sc._SHADOWS[5]
    ones = torch.ones(3, dtype=torch.int32)
    qsl = torch.tensor([0, Q, 2 * Q, 2 * Q], dtype=torch.int32)                 # request 2: padding, no rows
    slot0 = torch.tensor([1, 2, 0], dtype=torch.int32)
    for s_ in (1, 2):
        layer.kv_cache[1][s_] = torch.randn(H, K, K) * 0.1
    T = 3 * Q                                                                  # token rows 10..14: padding
    x = torch.randn(T, DIM).to(torch.bfloat16)
    g = (torch.randn(1, T, H, K) * 1.5).to(torch.bfloat16)
    b = (torch.randn(1, T, H) * 1.5).to(torch.bfloat16)
    sh.out.fill_(7.0)                                                          # stale native outputs
    out = torch.full((1, T, H, K), -3.0, dtype=torch.bfloat16)                 # stale verify outputs on padded rows
    layer._recoverssm_verify(x, g, b, qsl, slot0, ones, out=out)
    c0, c1 = sh.cmp.tolist()
    check("padded: only the two real requests' rows are compared, the padded rows' stale outputs are not",
          c0 == 2 * Q * H * K and c1 <= 0.01 * c0, f"({c1} of {c0} differ; compared {c0}, real rows x heads x V "
                                                  f"{2 * Q * H * K})")
    # (slot 0 is also where the native kernel stores the state after row 0, so the real requests' checkpoints are
    # gone by now; their outputs agreeing above shows the kernel started from them)
    check("padded: the padded request's private slot 0 holds the null block's state, untouched by the native kernel",
          torch.equal(sh.pool[3], layer.kv_cache[1][0]))

if "off" in SECTIONS:
    reset()
    buf = io.StringIO()
    old, sys.stderr = sys.stderr, buf
    try:
        a = Layer(4, 2, use=False)
        a2 = Layer(4, 2, use=False)
        b_ = Layer(4, 2, idx=5, backend="cute")
        c_ = Layer(4, 2, idx=7)
    finally:
        sys.stderr = old
    lines = buf.getvalue().splitlines()
    print(buf.getvalue(), end="")
    check("off: no private slots for a layer without the option, one with the CuTe verify, one not asked for",
          not sc._SHADOWS and not any(hasattr(z, "_k31_ssm_shadow") for z in (a, a2, b_, c_)))
    check("off: one line for the option being off (not one per layer), one for the CuTe layer",
          sum(x.startswith("K31 SSMCHECK off: the KDA layers run without --use-replayssm") for x in lines) == 1
          and sum(x.startswith("K31 SSMCHECK NOT RUNNING for layer 5: it runs the cute verify") for x in lines) == 1,
          f"({lines})")

if "off" in SECTIONS:
    reset()
    with torch.inference_mode():                   # vLLM may build the model under inference mode
        lay = Layer(4, 2)
    sh = sc._SHADOWS.get(5)
    try:
        sh.calls.add_(1)
        sh.n.index_add_(0, torch.tensor([1]), torch.tensor([1]))
        upd = True
    except Exception as ex:                        # noqa: BLE001
        upd = f"{type(ex).__name__}: {ex}"
    check("modes: slots made while the model is built under inference mode take in-place updates outside it",
          upd is True, "" if upd is True else f"({upd})")

if "wiring" in SECTIONS:
    probe = r"""
import os, sys
sys.path.insert(0, sys.argv[1])
try:
    import vllm  # noqa: F401
except Exception as ex:
    print("SKIP no vLLM here:", type(ex).__name__); sys.exit(0)
from k31_engine import hook
K, S = "vllm.models.kimi_k3.nvidia.kda", "vllm.v1.worker.gpu.model_states.recoverssm"
if os.environ.get("K31_SSM_CHECK") != "1":
    ok = S not in hook.PATCHES and hook.PATCHES.get(K) is hook._patch_kda
    print("WIRING off:", "OK" if ok else f"BAD {sorted(n for n in hook.PATCHES if 'recoverssm' in n or n == K)}")
    sys.exit(0 if ok else 1)
import importlib
km, sm = importlib.import_module(K), importlib.import_module(S)
orig_fn, orig_cs = km.kda_recoverssm_verify, sm.RecoverSSMState.commit_step
chained = hook.PATCHES.get(K) is not hook._patch_kda and S in hook.PATCHES
hook.PATCHES[K](km)
hook.PATCHES[S](sm)
ok = (chained and getattr(km.KimiK3DeltaAttention, "_k31_ssmcheck", False)
      and getattr(sm.RecoverSSMState, "_k31_ssmcheck", False)
      and km.kda_recoverssm_verify.__wrapped__ is orig_fn and sm.RecoverSSMState.commit_step.__wrapped__ is orig_cs
      and km.KimiK3DeltaAttention._recoverssm_verify.__wrapped__ is not None)
print("WIRING on:", "OK" if ok else "BAD")
sys.exit(0 if ok else 1)
"""
    for val in ("", "1"):
        env = {k: v for k, v in os.environ.items() if not k.startswith("K31_SSM_CHECK")}
        if val:
            env["K31_SSM_CHECK"] = val
        p = subprocess.run([sys.executable, "-I", "-c", probe, ENGINE], env=env, capture_output=True, text=True,
                           timeout=600)
        out = [x for x in (p.stdout + p.stderr).splitlines() if x.startswith(("WIRING", "SKIP", "K31 SSMCHECK"))]
        print("\n".join(out))
        if any(x.startswith("SKIP") for x in out):
            print(f"SKIP wiring (K31_SSM_CHECK={val or 'unset'}): no vLLM in this Python")
            continue
        want = "WIRING on: OK" if val else "WIRING off: OK"
        extra = (not val) or any(x.startswith("K31 SSMCHECK on: layers 0,46,90") for x in out)
        check(f"wiring: hook.py with K31_SSM_CHECK={val or 'unset'}", p.returncode == 0 and want in out and extra,
              "" if p.returncode == 0 else (p.stdout + p.stderr)[-600:])

print("SSMCHECK CPU: ALL PASS" if not FAIL else "SSMCHECK CPU: FAILED: " + "; ".join(FAIL), flush=True)
sys.exit(1 if FAIL else 0)
