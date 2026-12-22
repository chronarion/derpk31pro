"""K31_BAND_IDLE_S, the rest of the RTX's service kernel while nothing is answered (band.Bulk.park_if and the hook's thread),
without a GPU: the engine's own switch and its own step wrapper against a stand-in for the sidecar, which acknowledges each
switch after a while and keeps the order of them.
  1. park_if: a running kernel is parked while idle() holds, and counted; not when it rests already, and not when a step has
     come in between (idle() is asked again once the lock is held); a sidecar that does not answer raises, and the next step's
     switch reports it too
  2. a step that begins while a park is under way waits for it and restarts the kernel before its calls go out
  3. steps and parks at random against each other, through the hook's execute_model: during a step's calls the kernel runs,
     and a prompt step of more than K31_BAND_BULK_MIN rows still parks it
  4. the hook's thread: none with K31_BAND_IDLE_S=0 or without the bulk switch (K31_BAND_BULK=0); with both it parks after
     S seconds without a step, never while a step runs, once per pause, and again after the next step
  python3 engine/tests/test_band_idle_cpu.py      (in the image; "BAND IDLE: ALL PASS")"""
import os
import random
import sys
import threading
import time
import types

for k in [k for k in os.environ if k.startswith("K31_")]:
    del os.environ[k]
os.environ["K31_BAND_BULK"] = "1"
os.environ["K31_BAND_IDLE_S"] = "0.3"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.environ.get("ENGINE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from k31_engine import band, hook  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


class Sidecar:
    """The segment's words and the sidecar's side of the switch: a new MODE is acknowledged `delay` seconds later."""

    def __init__(self, delay=0.002):
        self.w = {band.Bulk.OFF_MODE: 0, band.Bulk.OFF_ACK: 0}
        self.delay, self.dead, self.stop, self.log = delay, False, False, []
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def bandhost_set(self, addr, off, v):
        self.w[off] = v

    def bandhost_get(self, addr, off):
        return self.w[off]

    def run(self):
        while not self.stop:
            want = self.w[band.Bulk.OFF_MODE]
            if want != self.w[band.Bulk.OFF_ACK] and not self.dead:
                time.sleep(self.delay)
                self.w[band.Bulk.OFF_ACK] = want
                self.log.append(want)
            time.sleep(0.0001)

    @property
    def parked(self):
        return self.w[band.Bulk.OFF_ACK] == 1


def bulk(delay=0.002):
    b = band.Bulk.__new__(band.Bulk)                      # (its __init__ maps the segment with CUDA)
    b.addr, b.host, b.mode, b._lock, b.idle_parks = 0, Sidecar(delay), False, threading.Lock(), 0
    return b


# ---------------------------------------------------------------------------------------------- 1. park_if
b = bulk()
check("1. a running kernel is parked while idle() holds, and counted", b.park_if(lambda: True) and b.mode and b.host.parked and b.idle_parks == 1)
check("1. one that rests already is left alone", not b.park_if(lambda: True) and b.idle_parks == 1 and b.host.log == [1])
b.set_mode(False)
check("1. the next step's switch restarts it", not b.mode and not b.host.parked and b.host.log == [1, 0])
check("1. not parked when idle() no longer holds", not b.park_if(lambda: False) and not b.mode and b.host.log == [1, 0])
asked = []
b._lock.acquire()                                         # a step holds the lock: park_if waits, then asks
stepped = [False]
t = threading.Thread(target=lambda: asked.append(b.park_if(lambda: not stepped[0])))
t.start()
time.sleep(0.02)
stepped[0] = True                                         # (a step came in while the thread waited)
b._lock.release()
t.join(5)
check("1. idle() is asked again once the lock is held", asked == [False] and not b.mode and b.host.log == [1, 0])
b.host.dead = True
try:
    with b._lock:
        b._set_mode(True, timeout_s=0.05)
    err = ""
except RuntimeError as ex:
    err = str(ex)
check("1. a sidecar that does not answer raises", "did not switch" in err and not b.mode, err)
b.host.stop = True

# ------------------------------------------------------------------------------- 2. a step during a park
b = bulk(delay=0.05)
t = threading.Thread(target=lambda: b.park_if(lambda: True))
t.start()
while b.host.w[band.Bulk.OFF_MODE] != 1:
    time.sleep(0.0001)
b.set_mode(False)                                         # the step's own switch, while the park still waits for its answer
check("2. a step that begins during a park waits for it and restarts the kernel", not b.host.parked and not b.mode and b.host.log == [1, 0], str(b.host.log))
t.join(5)
b.host.stop = True


# -------------------------------------------------------------------- 3. the hook's step wrapper against parks
class Runner:
    seen, bad, hold = [], [], 0.0

    def load_model(self):
        pass

    def execute_model(self, so):                          # the step's calls: the kernel has to run all the while
        big = so.total_num_scheduled_tokens > hook.BAND_BULK_MIN
        end = time.time() + self.hold
        while True:
            if hook._BULK[0].host.parked != big:
                self.bad.append(so.total_num_scheduled_tokens)
                break
            if time.time() >= end:
                break
        self.seen.append(so.total_num_scheduled_tokens)
        return len(self.seen)


hook._patch_runner(types.SimpleNamespace(GPUModelRunner=Runner))
r = Runner()


def step(n, hold=0.0):
    r.hold = hold
    return r.execute_model(types.SimpleNamespace(total_num_scheduled_tokens=n))


rng = random.Random(21)
flag_on = hook._flags.on


def slow_on(name, *a):                                    # (stretches the moment between a step's switch and its calls, where a
    if name == "K31_PROMPT_PROF":                         # park may no longer begin: the step is stamped before its switch)
        time.sleep(0.003)
    return flag_on(name, *a)


hook._flags.on = slow_on
b = hook._BULK[0] = bulk(delay=0.0003)
go, parks = [True], [0]


def parker():                                             # the hook's own test of idleness, after 6 ms without a step
    while go[0]:
        time.sleep(0.0001)                                # (without a rest this loop keeps the interpreter from the steps for 5 ms at a time)
        parks[0] += bool(b.park_if(lambda: not hook._IN_EXEC[0] and time.time() - hook._LAST_STEP[0] >= 0.006))


t = threading.Thread(target=parker, daemon=True)
t.start()
end = time.time() + 6
while time.time() < end:
    step(rng.choice((1, 5, 8, 20, 8192)), rng.random() * 0.002)
    time.sleep(rng.random() * 0.015)
go[0] = False
t.join(5)
hook._flags.on = flag_on
check("3. steps and parks at random: the kernel runs through every answer step and rests through every prompt step",
      not Runner.bad and parks[0] > 100, f"{len(Runner.seen)} steps, {parks[0]} parks between them, {len(Runner.bad)} steps that met the wrong mode")
b.host.stop = True

# ---------------------------------------------------------------------------------------- 4. the hook's thread
S = hook.BAND_IDLE_S
check("4. K31_BAND_IDLE_S is read", S == 0.3)
b = hook._BULK[0] = bulk()
hook.BAND_IDLE_S = 0.0
hook._band_idle_start()
check("4. no thread with K31_BAND_IDLE_S=0", hook._BAND.get("idle_thread") is None)
hook.BAND_IDLE_S = S
hook._BULK[0] = None
hook._band_idle_start()
check("4. no thread without the bulk switch (K31_BAND_BULK=0, or no RTX)", hook._BAND.get("idle_thread") is None)
hook._BULK[0] = b
hook._band_idle_start()
th = hook._BAND.get("idle_thread")
hook._band_idle_start()
check("4. one thread with both, as a daemon", th is not None and th.is_alive() and th.daemon and hook._BAND["idle_thread"] is th)
early = []
end = time.time() + 1.2                                   # steps every 50 ms for four times S: never parked
while time.time() < end:
    step(5)
    early.append(b.idle_parks)
    time.sleep(0.05)
check("4. not parked while steps keep coming", max(early) == 0)
step(5, hold=1.0)                                         # (a step longer than S)
check("4. not parked while a step runs, however long", b.idle_parks == 0 and not Runner.bad)
time.sleep(S + 0.6)
one = b.idle_parks
time.sleep(1.0)
check("4. parked after S seconds without a step, once a pause", one == 1 and b.idle_parks == 1 and b.host.parked)
step(5, hold=0.01)
check("4. the next step finds it running", not b.host.parked and not Runner.bad)
time.sleep(S + 0.6)
check("4. and it is parked again after the next pause", b.idle_parks == 2 and b.host.parked)

print("BAND IDLE: ALL PASS" if not fails else f"BAND IDLE: FAILED {fails}")
sys.exit(1 if fails else 0)
