"""CPU check of the residency's map writes (residency._write): thousands of ticks of the engine's own Residency._tick on
a simulated layer set (rows, RTX band, Grace bank, read and write-back buffers, the sidecar's record ring, each knowing
whose weights it holds), with reads and band entries that are late or fail and scores that drift like a conversation's.
A tick can give one expert two values (a refill lands and its record is replaced; a band entry is acknowledged and
replaced; a failed read gives a row back and it is taken again); an indexed write that names an entry twice leaves
either value on a GPU, so _write must name each entry once, with the last value. After every tick, as the next forward
would see it:
  1. no map write named an (layer, expert) twice (the simulated device keeps the first of two values: the worst case);
  2. every map entry (rows, bank, band) names a place that holds that expert's weights, completely written.
  python3 tests/test_map_writes_cpu.py          (in the image, no GPU; "MAP WRITES: ALL PASS")"""
import contextlib
import os
import sys
import types

os.environ["K31_RES_LOG_S"] = "1e9"
os.environ["K31_HAND_FEED"] = "1"
os.environ["K31_BAND_FEED"] = "0.4"
os.environ["K31_BAND_SWAP"] = "1"
os.environ["K31_ACCEPTED"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402

TICKS = int(os.environ.get("T_TICKS", "4000"))
E, N, NROW, NBAND = 896, 5, 60, 110
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


NOW = [0]                                                       # the tick being run


class Event:
    """Recorded at tick t: done from the next tick on (synchronize() waits)."""

    def __init__(self):
        self.t = None

    def record(self, s=None):
        self.t = NOW[0]

    def query(self):
        return self.t is not None and NOW[0] > self.t

    def synchronize(self):
        pass


class Stream:
    def __init__(self, *a, **k):
        pass

    def wait_stream(self, s):
        pass

    def wait_event(self, e):
        pass


MAIN = Stream()
torch.cuda.stream = lambda s: contextlib.nullcontext()
torch.cuda.Event = Event
torch.cuda.Stream = Stream
torch.cuda.current_stream = lambda dev=None: MAIN
stager = types.ModuleType("k31_engine.stager")
sys.modules["k31_engine.stager"] = stager
from k31_engine import residency as R  # noqa: E402

hook = types.ModuleType("k31_engine.hook")                      # (residency imports small names from it)
hook.LAM, hook._STEPS, hook._DEF, hook._BAND = 0.97, [0], {"count": None}, {"gb": None}
sys.modules["k31_engine.hook"] = hook

SIM = [None]
stager.extract_hi2 = lambda mod, row, layout, buf, blocks=0: SIM[0].extract(mod, row, buf)
stager.merge = lambda hi, lo, mod, row, layout, blocks=0: SIM[0].merge(hi, lo, mod, row)


class Fut:
    def __init__(self, at, run, fail, out):
        self.at, self.run, self.fail, self.out, self.ran = at, run, fail, out, False

    def _go(self):
        if not self.ran:
            self.ran = True
            if not self.fail:
                self.run()

    def done(self):
        if NOW[0] >= self.at:
            self._go()
            return True
        return False

    def result(self):                                           # (waits: the read ends now at the latest)
        self._go()
        if self.fail:
            raise OSError("simulated read failure")
        return self.out


class Ptr:
    def __init__(self, p):
        self.p = p

    def data_ptr(self):
        return self.p


class Sim:
    """N layers of 896 experts."""

    def __init__(self, seed, fail=0.0):
        self.rng = np.random.default_rng(seed)
        self.fail = fail
        self.bad, self.n_merge, self.dups = [], 0, {"row": 0, "bank": 0, "band": 0}
        r = self.r = R.Residency.__new__(R.Residency)
        layers = list(range(1, N + 1))
        rank = [self.rng.permutation(E) for _ in range(N)]
        rows = [rank[j][:NROW] for j in range(N)]
        band = [rank[j][NROW:NROW + NBAND] for j in range(N)]
        G = [300 + 20 * j for j in range(N)]                    # (layers with different banks, K31_BANK_MAP)
        bank = [rank[j][NROW + NBAND:NROW + NBAND + G[j]] for j in range(N)]
        self.row = [dict(zip(range(128, 128 + NROW), sorted(rows[j].tolist()))) for j in range(N)]   # row -> whose weights
        self.bank = [dict(enumerate(bank[j].tolist())) for j in range(N)]                     # slot -> whose record
        self.band = [dict(enumerate(band[j].tolist())) for j in range(N)]                     # band slot -> whose record
        self.buf, self.wb, self.ringrec = {}, {}, {}
        # ---- the Residency's state, as __init__ leaves it
        r.idx = layers
        r.st = [types.SimpleNamespace(idx=L, mod=j, bank=bank[j].tolist(), ring_ok=False,
                                      bank_cpu=[_BankSlot(self, j, s) for s in range(G[j])])
                for j, L in enumerate(layers)]
        r.P, r.dev, r.native, r.store, r.layout = 0.25, torch.device("cpu"), "", "", {"record_bytes": 1}
        r.merge_ok, r.k2 = True, False
        r.RL, r.n_wb_bad, r.write_expert = 1, 0, None
        nf = R.MAX_FLIGHT
        r.bufs = [(Ptr(("hi", b)), Ptr(("lo", b))) for b in range(nf)]
        r.buf_ev, r.free = [None] * nf, list(range(nf))
        r.PB = 0.2
        r.Gl = np.array(G, dtype=np.int64)
        r.G = int(r.Gl.max())
        r.bank_slot = np.full((N, E), -1, dtype=np.int64)
        r.bank_owner = np.full((N, r.G), -1, dtype=np.int64)
        for j in range(N):
            for s, e in enumerate(bank[j].tolist()):
                r.bank_slot[j, e], r.bank_owner[j, s] = s, e
        r.bank_ref = np.zeros((N, r.G), dtype=np.int64)
        r.bank_gen = np.zeros((N, r.G), dtype=np.int64)
        r.bank_busy = np.zeros((N, r.G), dtype=bool)
        for j in range(N):
            r.bank_busy[j, r.Gl[j]:] = True
        r.bank_coming = np.zeros((N, E), dtype=bool)
        r.band_slot = np.full((N, E), -1, dtype=np.int64)
        for j in range(N):
            for s, e in enumerate(band[j].tolist()):
                r.band_slot[j, e] = s
        r.banded = r.band_slot >= 0
        r.band_pending, r.band_wait, r.ring_copy, r.feed_bjobs = {}, [], [], []
        r.band_coming = np.zeros((N, E), dtype=bool)
        r.band_ok = np.ones(N, dtype=bool)
        r.band_free = [[] for _ in range(N)]
        r.rec_ring, r.ring_free = object(), list(range(8))
        for k in ("n_bswap", "n_bswap_ok", "n_bswap_skip", "n_ring", "n_ring_drive", "n_ring_err", "n_handfree",
                  "n_handfeed", "n_handfeed_ok", "n_feed", "n_feed_ok", "n_feed_fail", "n_feed_refill", "n_feed_drop",
                  "n_bank", "n_wb", "n_wb_evict", "n_acc", "acc_seen", "eager_tokens", "ring_head", "ring_tail",
                  "n_done", "n_bytes", "n_read_err", "n_tick", "tick_s", "n_done_log", "bytes_log", "job_s", "ring_rows"):
            setattr(r, k, 0)
        r.cw, r.fcredit, r.bcredit, r.credit = np.ones(N), np.zeros(N), np.zeros(N), np.zeros(N)
        r.bank_flight, r.flight, r.wb_flight = {}, {}, []
        r.hold, r.accepted, r.workers, r.swap_wb = False, True, 8, True
        r.wb_bufs, r.wb_free = [_Wb(b) for b in range(16)], list(range(16))
        r.wb_stream = Stream()
        r.last_scores = r.last_stats = r.rstream = r.tick_ev = None
        r.score = torch.zeros((N, E), dtype=torch.float32)
        r.stats = torch.zeros((N, 6), dtype=torch.int32)
        r.acc = torch.zeros(1, dtype=torch.int64)
        mk = lambda: (torch.zeros((N, E)), torch.zeros((N, 6), dtype=torch.int32), torch.zeros(1, dtype=torch.int64))  # noqa: E731
        r.ring = [mk() for _ in range(R.RING)]
        r.ring_ev, r.side = [None] * R.RING, Stream()
        r.row_of = [np.full(E, -1, dtype=np.int64) for _ in range(N)]
        r.res = []
        for j in range(N):
            for row, e in self.row[j].items():
                r.row_of[j][e] = row
            r.res.append(dict(self.row[j]))
        r.resident = np.stack([x >= 0 for x in r.row_of])
        r.coming_m = np.zeros_like(r.resident)
        r.Hl = np.full(N, NROW, dtype=np.int64)
        r.H = NROW
        r.t_log = 1e18
        r.pool = self
        r.band_cmd = self
        r._read_error = self.read_error
        # ---- the device's maps, written by the real _write (pinned buffers: plain memory here; fewer rows than a tick
        # can need, so that some writes take more than one)
        self.dev = {"row": np.stack(r.row_of).copy(), "band": r.band_slot.copy(), "bank": r.bank_slot.copy()}
        r.row_map, r.bank_map, r.band_map = (_Table(self, name) for name in ("row", "bank", "band"))
        r.upd_pin, r.upd_ev, r.upd_head = [torch.zeros((6, 3), dtype=torch.int64) for _ in range(8)], [None] * 8, 0
        self.seq, self.cmds = 0, {}
        self.pop = np.stack([self.rng.permutation(E) for _ in range(N)])        # what the conversation picks, by rank
        self.w = 1.0 / np.arange(1, E + 1) ** 0.9
        self.w /= self.w.sum()

    # ---- what the Residency calls
    def read_error(self, what, j, e, ex):
        self.r.n_read_err += 1

    def lag(self):
        return 1 + (int(self.rng.integers(2, 25)) if self.rng.random() < 0.3 else int(self.rng.integers(0, 3)))

    def submit(self, fn, *a):
        name = fn.__name__
        failing = self.rng.random() < self.fail
        at = NOW[0] + self.lag()
        if name == "_job":
            j, e, buf, slot = a
            self.buf[buf] = None
            if slot >= 0:
                self.expect(self.bank[j].get(slot) == e, f"promotion of {j},{e}: bank slot {slot} holds {self.bank[j].get(slot)}")

            def run():
                if slot >= 0:
                    self.expect(self.bank[j].get(slot) == e, f"promotion of {j},{e}: bank slot {slot} changed under it")
                self.buf[buf] = e
        elif name == "_bank_job":
            j, e, slot, _ev = a
            self.bank[j][slot] = None                           # being written from now on

            def run():
                self.bank[j][slot] = e
        elif name == "_ring_copy":
            j, b, row = a
            e = self.bank[j].get(b)
            self.ringrec[row] = None

            def run():
                self.expect(e is not None and self.bank[j].get(b) == e, f"ring copy of layer {j} slot {b} changed under it")
                self.ringrec[row] = e
        else:
            raise AssertionError(name)
        return Fut(at, run, failing, (Event(), 1) if name == "_job" else 1)

    def post(self, idx, e, slot, rec=0):
        self.seq += 1
        j = idx - 1
        self.expect(not (self.dev["band"][j] == slot).any(), f"band entry into slot {slot} of layer {j}, still mapped")
        if rec:
            self.expect(self.ringrec.get(rec - 1) == e, f"band entry of {j},{e}: the ring row holds {self.ringrec.get(rec - 1)}")
        self.band[j][slot] = None
        self.cmds[self.seq] = (NOW[0] + self.lag(), j, e, slot, self.rng.random() >= self.fail)
        return self.seq

    def poll(self):
        out = []
        for s, (at, j, e, slot, ok) in sorted(self.cmds.items()):
            if NOW[0] >= at:
                del self.cmds[s]
                if ok:
                    self.band[j][slot] = e
                out.append((s, 1 if ok else 2))
        return out

    def in_flight(self):
        return len(self.cmds)

    def extract(self, j, row, wb):
        self.wb[wb.b] = self.row[j].get(row)

    def merge(self, hi, lo, j, row):
        self.n_merge += 1
        self.expect(self.buf.get(hi[1]) is not None, "merge of a buffer that was not read")
        self.row[j][row] = self.buf.get(hi[1])

    # ---- checks
    def expect(self, ok, what):
        if not ok and len(self.bad) < 2000:
            self.bad.append((NOW[0], what))

    def forward(self):
        """What the next forward reads: every mapped place holds the expert it is mapped for."""
        for name, places in (("row", self.row), ("bank", self.bank), ("band", self.band)):
            m = self.dev[name]
            for j in range(N):
                es = np.nonzero(m[j] >= 0)[0]
                wrong = [int(e) for e in es.tolist() if places[j].get(int(m[j, e])) != e]
                if wrong:
                    self.expect(False, f"{name} map, layer {j}: {wrong[:3]} -> {[int(m[j, e]) for e in wrong[:3]]} holding "
                                       f"{[places[j].get(int(m[j, e])) for e in wrong[:3]]}")

    def step(self):
        rng, r = self.rng, self.r
        if rng.random() < 0.01:                                 # the conversation turns: some ranks change hands
            for j in range(N):
                k = rng.permutation(E)[:200]
                self.pop[j, np.sort(k)] = self.pop[j, k]
        tok = int(rng.integers(1, 5))
        sc = r.score.numpy()
        sc *= 0.5 ** (tok / 32)
        for j in range(N):
            e = self.pop[j, rng.choice(E, size=8 * tok, p=self.w)]
            np.add.at(sc[j], e, rng.random(e.size).astype(np.float32) ** 2)
        r.acc += tok
        NOW[0] += 1
        r.tick(5)
        self.forward()


class _BankSlot:
    """st.bank_cpu[slot] as a write-back's copy target."""

    def __init__(self, sim, j, s):
        self.sim, self.j, self.s = sim, j, s

    def copy_(self, src, non_blocking=False):
        sim, j, s = self.sim, self.j, self.s
        sim.bank[j][s] = sim.wb[src.b]                          # (visible at once; the host maps it only once landed)


class _Wb:
    def __init__(self, b):
        self.b = b


class _Table:
    """One of the device's maps: what an indexed write does to it, with the first of two values for one entry kept."""

    def __init__(self, sim, name):
        self.sim, self.name = sim, name

    def __setitem__(self, at, v):
        sim, seen = self.sim, set()
        for j, e, x in zip(at[0].tolist(), at[1].tolist(), v.tolist()):
            if (j, e) in seen:
                sim.dups[self.name] += 1
                sim.expect(False, f"the {self.name} map write names layer {j} expert {e} twice")
                continue
            seen.add((j, e))
            sim.dev[self.name][j, e] = x


def run(name, seed, fail):
    NOW[0] = 0
    sim = SIM[0] = Sim(seed, fail)
    for _ in range(TICKS):
        sim.step()
    r = sim.r
    d = (f"({NOW[0]} ticks: {sim.n_merge} promotions, {r.n_handfeed_ok} + {r.n_feed_ok} band entries, {r.n_bank} bank refills, "
         f"{r.n_wb} write-backs, {r.n_read_err} failed reads; named twice in one write: {sim.dups})")
    check(f"{name}: each write names an expert once", not any(sim.dups.values()), d)
    check(f"{name}: every mapped place holds its expert's weights", not sim.bad, str(sim.bad[:3]))
    check(f"{name}: busy enough to mean something", sim.n_merge > TICKS // 4 and r.n_handfeed_ok + r.n_feed_ok > TICKS // 8
          and r.n_bank > TICKS // 8)


run("reads on time or late", 3, 0.0)
run("some reads and entries fail", 4, 0.03)
print("MAP WRITES: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
