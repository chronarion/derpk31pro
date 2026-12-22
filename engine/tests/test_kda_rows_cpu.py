"""K31_KDA_ROWS (k31_engine/kdarows.py; docs/decode-kernels.md) without a GPU: (1) the variant's rows from a step's bound
and the room (5-row variants for 5 rows or fewer, the room's above, the room when off or unknown); (2) the patch on
stand-ins: the builder's metadata carries CommonAttentionMetadata.max_query_len, the commit sees its metadata's bound only
while it runs (also when it raises), the patch is idempotent; (3) the core's and the commit's launches hand their library
that variant (libraries stubbed), the room staying the records' stride, and the call sites pass the metadata's bound;
(4) vLLM's own code in the image, what the bound rests on: the KDA builder's signature and per-group build (no
dataclasses.replace that would drop the bound), the capture building through build() with the graph's promised length, a
uniform decode graph replayed only by steps of its rows, the metadata accepting the attribute, its commit through the
wrapper. The kernels' own variants on the same inputs: tests/test_kda_core_cpu.py (emulated), test_kda_core.py and
test_kda_commit.py (GPU).
   python3 tests/test_kda_rows_cpu.py      (in the image; "KDA ROWS CPU: ALL PASS")"""
import ctypes
import dataclasses
import inspect
import os
import sys
import types

os.environ.setdefault("TRITON_INTERPRET", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["K31_KDA_ROWS"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import kdarows as KR  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


# (1) the variant's rows
cases = [((8, None), 8), ((8, 0), 8), ((8, 1), 5), ((8, 3), 5), ((8, 4), 5), ((8, 5), 5), ((8, 6), 6), ((8, 7), 7),
         ((8, 8), 8), ((8, 9), 8), ((5, 3), 5), ((5, 5), 5), ((5, 8), 5), ((6, 4), 5), ((6, 6), 6), ((3, 3), 3),
         ((3, 1), 3), ((1, 1), 1)]
got = {c: KR.q_for(*c) for c, _ in cases}
check("q_for: today's 5-row variants for steps of 5 rows or fewer, the step's rows above, never past the room",
      all(got[c] == w for c, w in cases), str({c: (got[c], w) for c, w in cases if got[c] != w}))
KR.ON = False
check("q_for with K31_KDA_ROWS=0: the room, as before", [KR.q_for(8, r) for r in (None, 1, 5, 8)] == [8, 8, 8, 8]
      and KR.q_for(5, 3) == 5)
KR.ON = True


# (2) the patch on stand-ins
@dataclasses.dataclass
class Meta:
    num_spec_decodes: int = 1
    seen: list = dataclasses.field(default_factory=list)

    def commit_recoverssm_state(self, num_accepted_tokens):
        self.seen.append(KR.commit_rows())
        if num_accepted_tokens == "raise":
            raise ValueError("planted")
        return "done"


class Builder:
    def build(self, common_prefix_len, common_attn_metadata, num_accepted_tokens=None, num_decode_draft_tokens_cpu=None,
              fast_build=False):
        return Meta()

    def build_for_cudagraph_capture(self, common_attn_metadata):          # (GDN's: through self.build, positionally)
        return self.build(0, common_attn_metadata, None, None)


mod = types.SimpleNamespace(KimiK3KDAMetadataBuilder=Builder, KimiK3KDAMetadata=Meta)
logged = []
_log0, KR._LOG = KR._LOG, logged.append
KR.patch(mod)
b1, c1 = Builder.build, Meta.commit_recoverssm_state
KR.patch(mod)
KR._LOG = _log0
check("patch: wraps the builder's build and the metadata's commit once (a second patch does nothing)",
      getattr(b1, "_k31_rows", False) and getattr(c1, "_k31_rows", False) and Builder.build is b1
      and Meta.commit_recoverssm_state is c1 and len(logged) == 1, str(logged))
bd = Builder()
m5 = bd.build(0, types.SimpleNamespace(max_query_len=5), None, None)
m8 = bd.build_for_cudagraph_capture(types.SimpleNamespace(max_query_len=8))
mn = bd.build(0, types.SimpleNamespace(max_query_len=None))
mx = bd.build(0, types.SimpleNamespace())
check("the builder's metadata carries max_query_len (eager and at capture); none when the metadata has none",
      KR.rows_of(m5) == 5 and KR.rows_of(m8) == 8 and KR.rows_of(mn) is None and KR.rows_of(mx) is None
      and KR.rows_of(types.SimpleNamespace()) is None)
r = m5.commit_recoverssm_state(1)
try:
    m8.commit_recoverssm_state("raise")
    raised = False
except ValueError:
    raised = True
check("the commit sees its own metadata's bound while it runs, none after (also when it raises)",
      r == "done" and m5.seen == [5] and m8.seen == [8] and raised and KR.commit_rows() is None)


# (3) the launches hand their library the variant; the room stays the stride
class Lib:
    def __init__(self):
        self.calls = []

    def kdacore_launch(self, stream, args, nh, nb, q, pdl):
        self.calls.append(("core", nh, nb, q, ctypes.cast(args, ctypes.POINTER(kdacore._Args)).contents.q_rec))
        return 0

    def kdacommit_launch(self, stream, args, blocks, q):
        self.calls.append(("commit", blocks, q, ctypes.cast(args, ctypes.POINTER(kdacommit._Args)).contents.q))
        return 0


torch.cuda.current_stream = lambda *a, **k: types.SimpleNamespace(cuda_stream=0)     # (no GPU: the stream handle only)
from k31_engine import kdacommit, kdacore  # noqa: E402

lib = Lib()
kdacore._S["lib"] = lib
kdacommit._S["lib"] = lib
H, K, ROOM = 2, 128, 8
dim = H * K
L = 3 + ROOM - 1
ops = dict(conv_state=torch.zeros(4, L, 3 * dim, dtype=torch.bfloat16), state=torch.zeros(4, H, K, K),
           conv_weight=torch.zeros(3 * dim, 4), A_log=torch.zeros(H), dt_bias=torch.zeros(dim),
           fb=torch.zeros(dim, K, dtype=torch.float8_e4m3fn), fb_s=torch.zeros(dim, dtype=torch.bfloat16),
           norm_weight=torch.ones(K, dtype=torch.bfloat16),
           records=types.SimpleNamespace(correction=torch.zeros(3, H, ROOM, K), key_gate=torch.zeros(3, H, ROOM, 2 * K,
                                                                                                     dtype=torch.bfloat16)),
           lower=-5.0, eps=1e-5, heads=H)
why = kdacore.Core.check(**ops)
core = kdacore.Core(**ops)
p = torch.zeros(8, (4 * dim + K + H + 127) // 128 * 128, dtype=torch.bfloat16)      # (in_proj's rows, PITCH apart)
qsl, slots, out = torch.tensor([0, 5], dtype=torch.int32), torch.tensor([1], dtype=torch.int32), torch.zeros(8, dim,
                                                                                                           dtype=torch.bfloat16)
for rows in (None, 1, 4, 5, 6, 8):
    core.launch(p, qsl, slots, out, rows=rows)
core.launch(p, qsl, slots, out, 1, 1, rows=5)
want = [("core", 2, 1, q, ROOM) for q in (8, 5, 5, 5, 6, 8)] + [("core", 1, 1, 5, ROOM)]
check("the core: the variant by the call's rows (none: the room), the records' room still the stride",
      why is None and lib.calls == want, f"{why} {lib.calls}")
lib.calls.clear()
a = kdacommit._Args()
a.q, a.blocks = ROOM, 152
for rows in (None, 3, 5, 6, 7, 8):
    kdacommit.launch(a, slots, 1, 0, 48, rows)


@dataclasses.dataclass
class Meta2:
    num_spec_decodes: int = 1

    def commit_recoverssm_state(self, num_accepted_tokens):     # (vLLM's commit, inside which _Fold launches the kernel)
        kdacommit.launch(a, slots, 1, 0, 48, KR.commit_rows())


class Builder2:
    def build(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        return Meta2()


KR.patch(types.SimpleNamespace(KimiK3KDAMetadataBuilder=Builder2, KimiK3KDAMetadata=Meta2))
for mq in (5, 8):
    Builder2().build(0, types.SimpleNamespace(max_query_len=mq)).commit_recoverssm_state(1)
want = [("commit", 152, q, ROOM) for q in (8, 5, 5, 6, 7, 8)] + [("commit", 152, 5, ROOM), ("commit", 152, 8, ROOM)]
check("the commit: the variant by the committing step's rows (none: the room), the room still the stride",
      lib.calls == want, str(lib.calls))
src_core = inspect.getsource(kdacore.patch)
src_fold = inspect.getsource(kdacommit._Fold)
check("the call sites pass the metadata's bound (the core's forward, the commit's fold)",
      src_core.count("rows=kdarows.rows_of(m)") == 1 and "kdarows.commit_rows()" in src_fold)

# (4) vLLM's code in the image
try:
    from vllm.models.kimi_k3.nvidia import kda_metadata as km
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.attention.backends import gdn_attn
    from vllm.v1.worker.gpu import attn_utils, cudagraph_utils as cgu
    from vllm.v1.worker.gpu.model_states import mamba_hybrid
    from vllm.config import CUDAGraphMode
    imported = True
except Exception as ex:                                      # noqa: BLE001
    imported = False
    check("vLLM's modules import on the CPU", False, f"{type(ex).__name__}: {ex}")
if imported:
    sig = list(inspect.signature(km.KimiK3KDAMetadataBuilder.build).parameters)[:3]
    check("vLLM: the KDA builder's build(self, common_prefix_len, common_attn_metadata, ...) and the common metadata's "
          "max_query_len", sig == ["self", "common_prefix_len", "common_attn_metadata"]
          and "max_query_len" in [f.name for f in dataclasses.fields(CommonAttentionMetadata)], str(sig))
    cap = inspect.getsource(gdn_attn.GDNAttentionMetadataBuilder.build_for_cudagraph_capture)
    init = inspect.getsource(gdn_attn.GDNAttentionMetadataBuilder.__init__)
    bam = inspect.getsource(attn_utils.build_attn_metadata)
    check("vLLM: a capture builds through self.build; the KDA builder is not reused across groups by replace(); the "
          "common metadata takes the batch's max_query_len",
          "self.build(" in cap and "type(self) is GDNAttentionMetadataBuilder" in init
          and "max_query_len=max_query_len" in bam and "build_metadata_for_cudagraph_capture" in bam)
    pic = inspect.getsource(cgu.prepare_inputs_to_capture)
    cap_call = inspect.getsource(cgu.ModelCudaGraphManager.capture)
    pa = inspect.getsource(mamba_hybrid.MambaHybridModelState.prepare_attn)
    check("vLLM: a graph is captured with its promised length (the varlen bound or the uniform count) and prepare_attn "
          "prefers it", "max_query_len=desc.max_query_len or desc.uniform_token_count" in cap_call
          and "max_query_len=max_query_len" in pic and "max_query_len = input_batch.max_query_len" in pa)
    D = cgu.BatchExecutionDescriptor
    full5 = D(cg_mode=CUDAGraphMode.FULL, num_tokens=5, num_reqs=1, uniform_token_count=5)
    full8 = D(cg_mode=CUDAGraphMode.FULL, num_tokens=16, num_reqs=2, uniform_token_count=8)
    var8 = D(cg_mode=CUDAGraphMode.FULL, num_tokens=16, num_reqs=16, max_query_len=8)
    ok = lambda d, n, t, u, mq: cgu._is_compatible(d, n, t, u, 0, mq, 1)               # noqa: E731
    check("vLLM: a uniform decode graph is replayed only by steps of its rows; a varlen one up to its bound",
          ok(full5, 1, 5, 5, 5) and not ok(full5, 1, 5, None, 5) and not ok(full5, 1, 8, 8, 8)
          and ok(full8, 2, 16, 8, 8) and not ok(full8, 2, 10, 5, 5) and not ok(full8, 2, 13, None, 8)
          and ok(var8, 2, 13, None, 8) and not ok(var8, 2, 13, None, None))
    km_meta = object.__new__(km.KimiK3KDAMetadata)
    try:
        object.__setattr__(km_meta, "_k31_rows", 5)
        settable = KR.rows_of(km_meta) == 5
    except Exception:                                        # noqa: BLE001
        settable = False
    check("vLLM: the KDA metadata takes the bound as an attribute", settable)
    KR.patch(km)
    w_build, w_commit = km.KimiK3KDAMetadataBuilder.build, km.KimiK3KDAMetadata.commit_recoverssm_state
    KR.patch(km)
    seen = []
    ctx = types.SimpleNamespace(commit=lambda *a, **k: seen.append((KR.commit_rows(), a[0])))
    md = object.__new__(km.KimiK3KDAMetadata)
    for k_, v_ in dict(num_spec_decodes=1, _k31_rows=8, recoverssm_context=ctx,
                       recoverssm_commit=km.KDARecoverSSMCommitMetadata(
                           state_indices=torch.tensor([[3]]), query_start_loc=torch.tensor([0, 8]), request_indices=None,
                           align=None)).items():
        object.__setattr__(md, k_, v_)
    r = md.commit_recoverssm_state("acc")
    check("vLLM: the patch wraps the image's builder and metadata once; its commit runs with its bound, none after",
          getattr(w_build, "_k31_rows", False) and getattr(w_commit, "_k31_rows", False)
          and km.KimiK3KDAMetadataBuilder.build is w_build and km.KimiK3KDAMetadata.commit_recoverssm_state is w_commit
          and r is None and seen == [(8, "acc")] and KR.commit_rows() is None, str(seen))
print("KDA ROWS CPU: " + ("ALL PASS" if not fails else "FAILED: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
