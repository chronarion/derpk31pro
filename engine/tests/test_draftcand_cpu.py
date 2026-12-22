"""K31_DRAFT_CAND's wiring (k31_engine/draftcand.py) without a GPU, on stand-ins for the speculator, the runner and the
kernels' library: (1) the argument structures have the sizes the built library reports (skipped in a tree without
engine/band/libdraftcand.so); (2) why_not(): the served drafter is taken, and each thing the kernels do not serve is
named (another count of drafts, a confidence head, draft top-k, a scaled head, other weights or buffers, ...); (3) bind()
and the drafting step: the rows of the drafter's head, the selection and the drafts launched with the speculator's own
buffers and the draft top-p's, one kernel for one conversation and one a position for several, vLLM's loop beyond 8
conversations; (4) off: bind() leaves vLLM's loop and says why; (5) vLLM's own DSparkSpeculator has the names used here.
   python3 tests/test_draftcand_cpu.py      (in the image; "DRAFT CAND CPU: ALL PASS")"""
import ctypes
import inspect
import os
import sys
import types

os.environ["K31_DRAFT_CAND"] = "1"
os.environ.setdefault("TRITON_INTERPRET", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import torch  # noqa: E402

from k31_engine import draftcand as C  # noqa: E402

fails = []
logged = []
C._LOG = logged.append


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


# ---- 1. the built library's structures
V, N, NP = 163840, 5120, 4
so = os.path.join(HERE, "..", "band", "libdraftcand.so")
if os.path.exists(so):
    lib = ctypes.CDLL(so)
    got = [lib.draftcand_sizes(k) for k in range(5)]
    check("the built library's argument sizes, vocabulary, candidates and positions are this module's",
          got == [ctypes.sizeof(C._Sel), ctypes.sizeof(C._Step), V, N, NP], str(got))
else:
    print("SKIP the built library (run build.sh first)")


# ---- the stand-ins
class Lib:
    """The library's entry points: every launch's arguments, copied."""

    def __init__(self):
        self.calls = []

    def draftcand_sizes(self, k):
        return [ctypes.sizeof(C._Sel), ctypes.sizeof(C._Step), V, N, NP, 0][k]

    def _take(self, kind, cls, args):
        a = cls.from_buffer_copy(ctypes.cast(args, ctypes.POINTER(cls)).contents)
        self.calls.append((kind, a))
        return 0

    def draftcand_select(self, stream, args):
        return self._take("select", C._Sel, args)

    def draftcand_step(self, stream, args):
        return self._take("step", C._Step, args)

    def draftcand_draft(self, stream, args):
        return self._take("draft", C._Step, args)


class UnquantizedEmbeddingMethod:
    pass


bf16 = torch.bfloat16
w = lambda r, c: types.SimpleNamespace(weight=torch.zeros(1, dtype=bf16).expand(r * c).reshape(r, c).contiguous()        # noqa: E731
                                       if r * c < 1 << 20 else torch.empty((r, c), dtype=bf16),
                                       quant_method=UnquantizedEmbeddingMethod())
HEADS = types.SimpleNamespace(markov_w1=w(V, 512), markov_w2=w(V, 512))
VALUES = torch.empty((8, 4, V), dtype=bf16)


class Model:
    def __init__(self):
        self.model = types.SimpleNamespace(markov_head=types.SimpleNamespace(markov_w1=HEADS.markov_w1,
                                                                             markov_w2=HEADS.markov_w2))
        self.logits_processor = types.SimpleNamespace(scale=1.0, soft_cap=None, logits_as_input=False, org_vocab_size=V,
                                                      head_dtype=None)
        self.asked = []

    def markov_embed(self, t):
        return t

    def markov_bias(self, e):
        return e

    def compute_draft_logits(self, hidden):
        self.asked.append(hidden)
        self.logits = torch.empty((hidden.shape[0], V), dtype=bf16)
        return self.logits


class Spec:
    def __init__(self):
        self.model, self.device = Model(), torch.device("cpu")
        self.num_speculative_steps = 4
        self.draft_logits = types.SimpleNamespace(values=VALUES, row_mapping=None)
        self.draft_tokens = torch.zeros((8, 4), dtype=torch.int64)
        self.input_buffers = types.SimpleNamespace(input_ids=torch.zeros(64, dtype=torch.int32))
        self.sample_idx_mapping = torch.arange(8).repeat_interleave(4)
        self.sample_pos = torch.zeros(32, dtype=torch.int64)
        self.sample_indices = torch.arange(32)
        self._anchor_idx = torch.arange(8) * 5
        self.temperature, self.seeds = torch.ones(8), torch.zeros(8, dtype=torch.int64)
        self.stock = []

    def _sample_sequential(self, num_reqs, head_hidden):
        self.stock.append(num_reqs)

    def propose(self, *a, **k):
        return ("proposed", a, k)


C._S["lib"] = L = Lib()
torch.cuda.current_stream = lambda *a, **k: types.SimpleNamespace(cuda_stream=0)
_zeros = torch.zeros
torch.zeros = lambda *a, pin_memory=False, **k: _zeros(*a, **k)                  # (no pinned memory without a GPU)

# ---- 2. why_not
check("the served drafter is taken", C.why_not(Spec()) == "", C.why_not(Spec()))


def refused(what, change, word):
    s = Spec()
    change(s)
    why = C.why_not(s)
    check(f"refused: {what}", word in why, repr(why))


refused("3 or 7 drafts a step", lambda s: setattr(s, "num_speculative_steps", 7), "7 drafted tokens")
refused("a confidence head", lambda s: setattr(s, "use_confidence_head", True), "confidence")
refused("draft top-k", lambda s: setattr(s, "_draft_topk", 8), "top-k")
refused("a drafter that samples in its own kernels", lambda s: setattr(s.model, "sample_sequential", 1), "own kernels")
refused("a reduced draft vocabulary", lambda s: setattr(s, "_d2t_scatter_index", 1), "vocabulary")
refused("a scaled head", lambda s: setattr(s.model.logits_processor, "scale", 0.5), "logits processor")
refused("another rank of the Markov head", lambda s: setattr(s.model.model.markov_head, "markov_w1", w(V, 256)), "Markov weights")
refused("a smaller vocabulary", lambda s: setattr(s.model.logits_processor, "org_vocab_size", 1000), "vocabulary 1000")
refused("no logits kept for the verifier", lambda s: setattr(s, "draft_logits", None), "no draft logits")
refused("FP32 rows for the verifier", lambda s: setattr(s.draft_logits, "values", torch.empty((1, 4, V))), "torch.float32")
refused("the drafts' argmax", lambda s: s.__dict__.update(_k31_dtopp_state=types.SimpleNamespace(argmax=True)), "ARGMAX")
refused("int32 drafted tokens", lambda s: setattr(s, "draft_tokens", torch.zeros((8, 4), dtype=torch.int32)), "buffers")

# ---- 3. bind and the drafting step
spec = Spec()
tp = types.SimpleNamespace(argmax=False, topp=torch.ones(8), topk=torch.zeros(8, dtype=torch.int32))
spec.__dict__["_k31_dtopp_state"] = tp
hidden = torch.arange(40 * 8, dtype=torch.float32).view(40, 8)
C.bind(types.SimpleNamespace(speculator=spec))
check("bind says what it serves", len(logged) == 1 and "5120 of 163840 tokens, 4 positions" in logged[0], str(logged))
st = C._S["st"]
for R in (1, 3):
    L.calls.clear()
    spec.model.asked.clear()
    spec._sample_sequential(R, hidden)
    sel, rest = L.calls[0], L.calls[1:]
    a = sel[1]
    h0, b0 = spec.model.asked[0], spec.model.logits
    want = [("draft", 0)] if R == 1 else [("step", i) for i in range(4)]
    d = rest[0][1]
    check(f"{R} conversation(s): the head on the drafted rows, the selection over the vocabulary, then the drafts",
          len(spec.model.asked) == 1 and torch.equal(h0, hidden[: 4 * R]) and sel[0] == "select"
          and (a.R, a.n, a.s0, a.ns, a.base, a.base_stride) == (R, 4, 0, 320, b0.data_ptr(), V)
          and (a.idx, a.cache, a.cs0, a.cs1) == (spec.sample_idx_mapping.data_ptr(), VALUES.data_ptr(), 4 * V, V)
          and [(k, x.i) for k, x in rest] == want and all((x.R, x.n) == (R, 4) for _, x in rest)
          and (d.ci0, d.cv1) == (st.ci[0].data_ptr(), st.cv[1].data_ptr()), str([k for k, _ in L.calls]))
    check(f"{R} conversation(s): the speculator's own buffers and the draft top-p's",
          (d.w1, d.w2, d.ids, d.anchor, d.tok, d.tok_stride) == (HEADS.markov_w1.weight.data_ptr(), HEADS.markov_w2.weight.data_ptr(),
                                                                 spec.input_buffers.input_ids.data_ptr(), spec._anchor_idx.data_ptr(),
                                                                 spec.draft_tokens.data_ptr(), 4)
          and (d.idx, d.pos, d.temp, d.seeds) == tuple(t.data_ptr() for t in (spec.sample_idx_mapping, spec.sample_pos,
                                                                              spec.temperature, spec.seeds))
          and (d.topp, d.topk) == (tp.topp.data_ptr(), tp.topk.data_ptr()) and d.cache == VALUES.data_ptr())
L.calls.clear()
spec._sample_sequential(9, hidden)
check("9 conversations: vLLM's loop", spec.stock == [9] and not L.calls)
check("propose returns what it returned", spec.propose(1, k=2) == ("proposed", (1,), {"k": 2}))
bare = Spec()
C.bind(types.SimpleNamespace(speculator=bare))
L.calls.clear()
bare._sample_sequential(1, hidden)
check("without the draft top-p: null pointers for it", L.calls[1][1].topp is None and L.calls[1][1].topk is None)

# ---- 4. off
logged.clear()
seven = Spec()
seven.num_speculative_steps = 7
C.bind(types.SimpleNamespace(speculator=seven))
seven._sample_sequential(1, hidden)
C.bind(types.SimpleNamespace(speculator=None))
check("DRAFTS=7, and no drafter: vLLM's loop, and a line that says why",
      seven.stock == [1] and len(logged) == 2 and "7 drafted tokens" in logged[0] and "no drafter" in logged[1], str(logged))

# ---- 5. vLLM's speculator
try:
    from vllm.v1.worker.gpu.spec_decode.dspark import speculator as sp
    cls = sp.DSparkSpeculator
    text = "".join(inspect.getsource(k) for k in cls.__mro__ if k.__module__.startswith("vllm."))
    names = ("sample_indices", "sample_idx_mapping", "sample_pos", "_anchor_idx", "draft_tokens", "draft_logits",
             "num_speculative_steps", "input_buffers", "temperature", "seeds", "compute_draft_logits", "markov_embed", "markov_bias")
    missing = [x for x in names if x not in text]
    sig = list(inspect.signature(cls._sample_sequential).parameters)
    call = inspect.getsource(cls._generate_draft)
    check("vLLM: DSparkSpeculator._sample_sequential(self, num_reqs, head_hidden) and every name used here",
          sig == ["self", "num_reqs", "head_hidden"] and not missing and "self._sample_sequential(num_reqs, head_hidden)" in call,
          f"{sig} missing {missing}")
except Exception as ex:                                      # noqa: BLE001
    check("vLLM's speculator imports on the CPU", False, f"{type(ex).__name__}: {ex}")
print("DRAFT CAND CPU: " + ("ALL PASS" if not fails else "FAILED: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
