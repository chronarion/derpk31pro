"""CPU check of K31_J0 (hook._joint_moe, Fable round 16's J0), no GPU: level 2's joint MoE section run with stand-ins
for CUDA streams and events (every launch, record and wait logged with its stream) and for the kernels (the band send,
unitk's plan, the stagers, the cut-mean sums, MegaMoE, the band finish), once with J0 off and once on:
  1. with the band (2 and 4 verify blocks, the cut-mean on and off): the J0 run's log is the off run's log with one
     entry more, the main stream's wait for the event recorded on the band stream after the last send, placed right
     before MegaMoE's launch; the outputs are equal;
  2. without the band (no send, band_ev None): the two logs are equal.
  python3 tests/test_j0_cpu.py      (in the image: torch on CPU; /engine on sys.path)
"""
import contextlib
import itertools
import os
import sys
import types

os.environ.pop("K31_J0", None)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import hook, unitk  # noqa: E402
from k31_engine import defer as dm  # noqa: E402

fails = []
LOG = []
_ids = itertools.count(1)


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


class FakeStream:
    device = torch.device("cpu")

    def __init__(self, name=None):
        self.name = name or f"s{next(_ids)}"

    def wait_event(self, ev):
        LOG.append(("wait_event", self.name, ev.name))

    def wait_stream(self, other):
        LOG.append(("wait_stream", self.name, other.name))


class FakeEvent:
    def __init__(self, *a, **k):
        self.name = f"e{next(_ids)}"

    def record(self, stream=None):
        LOG.append(("record", (stream or CUR[-1]).name, self.name))


MAIN = FakeStream("main")
CUR = [MAIN]


@contextlib.contextmanager
def fake_stream_ctx(s):
    CUR.append(s)
    try:
        yield
    finally:
        CUR.pop()


torch.cuda.current_stream = lambda *a, **k: CUR[-1]
torch.cuda.Stream = lambda *a, **k: FakeStream()
torch.cuda.Event = FakeEvent
torch.cuda.stream = fake_stream_ctx


def launch(name):
    LOG.append(("launch", CUR[-1].name, name))


def fake_send(st, x, topk_ids, topk_weights, hinted=False, served=False):
    launch(f"send {x.shape[0]} rows")
    st._gb.st[1] += 1                                   # the call's tag


def fake_plan(ids, w, row_map, bank_map, strong, S, **k):
    launch(f"plan {ids.shape[0]} rows, slots {S}")
    T = ids.shape[0]
    return (ids.int() % 7).int(), torch.full((16,), S, dtype=torch.int32)


def fake_cut_mean_pre(msum, rows, ids, w, mean, pids=None, band=None, served=None):
    launch(f"cut-mean {rows.shape[0]} rows")
    msum.fill_(0.5)


def fake_megamoe(self, x, w, rows, shared):
    launch(f"MegaMoE {x.shape[0]} rows")
    return (x[:, :64].float() * 2 + rows[:, :1].float()).to(torch.bfloat16).contiguous()


def fake_finish(st, out, msum=None, rstd=None, eps=0.0):
    launch(f"finish {out.shape[0]} rows, tag {int(st._gb.st[1])}")
    out.add_(1.0 if msum is None else 2.0)


hook._band_send = fake_send
hook._band_finish = fake_finish
unitk.plan = fake_plan
dm.cut_mean_pre = fake_cut_mean_pre
dm.cut_mean = lambda out, rows, ids, w, mean, **k: (launch(f"cut-mean in place {out.shape[0]} rows"), out.add_(0.25))
hook._orig["forward"] = fake_megamoe


def run(j0: bool, band: bool, nblocks: int, mean: bool):
    LOG.clear()
    CUR[:] = [MAIN]
    hook.J0 = j0
    hook._BSIDE["stream"] = None
    hook._FIN["stream"] = None
    hook._FIN.pop("ev", None)
    T = 5 * nblocks
    gb = types.SimpleNamespace(st=torch.zeros(8, dtype=torch.int64))
    hook._BAND["gb"] = gb if band else None
    hook._BAND["fused"] = object() if band else None
    hook._JT["msum"] = torch.zeros(T, 64)
    stage_log = []
    st = types.SimpleNamespace(
        idx=3, row_map=torch.zeros(896, dtype=torch.int32), bank_map=torch.zeros(896, dtype=torch.int32), band_map=torch.zeros(896, dtype=torch.int32) if band else None,
        band_ok=True, msum=torch.zeros(8, 64) if band else None, cut_mean=torch.zeros(4) if mean else None,
        jtags=torch.zeros(4, dtype=torch.int64), jserved=[None] * 4, jrstd=torch.zeros(T), up_eps=1e-6,
        jstagers=[(lambda g: (lambda ptr, stage: (launch(f"stage group {g}"), stage_log.append(g))))(g)
                  for g in range(hook.GROUPS)],
        bank_ptr=0, strong=3, score=None, stats=None, resmax=16, stage_cap=None, _gb=gb)
    g = torch.Generator().manual_seed(nblocks)
    x = torch.randn(T, 128, generator=g).to(torch.bfloat16)
    w = torch.rand(T, 16, generator=g)
    ids = torch.randint(0, 896, (T, 16), generator=g)
    chunks = [(0, T, [(5 * j, 5 * j + 5) for j in range(nblocks)])]
    fronts = [(x, w, ids)]
    lds = [FakeEvent()]
    out = hook._joint_moe(None, st, chunks, fronts, lds)
    return canon(LOG), out.clone()


def canon(log):
    """stream and event names by order of first appearance (each run makes its own objects)"""
    names = {"main": "main"}
    out = []
    for e in log:
        f = []
        for v in e[1:]:
            if isinstance(v, str) and (v[:1] in ("s", "e")) and v[1:].isdigit():
                v = names.setdefault(v, f"{'S' if v[0] == 's' else 'E'}{len(names)}")
            f.append(v)
        out.append((e[0], *f))
    return out


for band, nb, mean in ((True, 2, True), (True, 4, True), (True, 2, False), (False, 2, True), (False, 4, False)):
    log0, out0 = run(False, band, nb, mean)
    log1, out1 = run(True, band, nb, mean)
    same_out = torch.equal(out0.view(torch.int16), out1.view(torch.int16))
    what = f"{'band' if band else 'no band'}, {nb} blocks, cut-mean {'on' if mean else 'off'}"
    if not band:
        check(f"J0 {what}: the same launches, records and waits; outputs equal", log0 == log1 and same_out,
              f"({len(log0)} log entries)")
        continue
    extra = [e for e in log1 if e not in log0 or log1.count(e) != log0.count(e)]
    mm = [i for i, e in enumerate(log1) if e[0] == "launch" and e[2].startswith("MegaMoE")]
    i = mm[0] if mm else -1
    sends = [k for k, e in enumerate(log1) if e[0] == "launch" and e[2].startswith("send")]
    rec_after = [e for e in log1[sends[-1] + 1:] if e[0] == "record" and e[1] == log1[sends[-1]][1]] if sends else []
    band_ev = rec_after[0][2] if rec_after else None
    ok_pos = i > 0 and log1[i - 1] == ("wait_event", "main", band_ev) and log1[i][1] == "main"
    ok_rest = log1[:i - 1] + log1[i:] == log0 if i > 0 else False
    check(f"J0 {what}: one wait more, main on the band stream's event after the {nb} sends, right before MegaMoE; "
          "every other launch, record and wait as without J0; outputs equal",
          len(log1) == len(log0) + 1 and ok_pos and ok_rest and same_out and len(extra) == 1,
          f"(extra {extra}, sends {len(sends)}, MegaMoE at {i})")
print(f"J0 CPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
