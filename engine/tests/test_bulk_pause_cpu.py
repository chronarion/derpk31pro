"""CPU checks of K31_BULK_RES_PAUSE (residency.Residency._paused and the tick's gates):
  - nothing is paused without the hook's bulk_mode, with bulk mode off, or with the flag empty
  - with bulk mode on, the flag's kinds ("feed", "bank", "swaps") come back as listed; the control file's value wins
    over the environment's and is read at each call (a runtime flag)
  - the tick's three new-work loops (promotion swaps, bank refills, band feed) and the feed refills are gated by them
    (the gate sits on the loops only: the credits keep accruing)
  python3 tests/test_bulk_pause_cpu.py      (in the image: torch on CPU; /engine on sys.path)
"""
import inspect
import json
import os
import sys
import tempfile
import types

tmp = tempfile.mkdtemp()
os.environ["K31_FLAGS_FILE"] = os.path.join(tmp, "flags.json")
os.environ.pop("K31_BULK_RES_PAUSE", None)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from k31_engine import flags  # noqa: E402
from k31_engine.residency import Residency  # noqa: E402

fails = []


def check(cond, what):
    if not cond:
        fails.append(what)


r = types.SimpleNamespace()
check(Residency._paused(r) == (), "no bulk_mode attribute: nothing paused")
mode = {"on": False}
r.bulk_mode = lambda: mode["on"]
os.environ["K31_BULK_RES_PAUSE"] = "feed,bank"
check(Residency._paused(r) == (), "bulk mode off: nothing paused")
mode["on"] = True
check(Residency._paused(r) == ("feed", "bank"), f"bulk mode on, env feed,bank: {Residency._paused(r)}")
with open(flags.PATH, "w") as f:
    json.dump({"K31_BULK_RES_PAUSE": "swaps"}, f)
flags.refresh()
check(Residency._paused(r) == ("swaps",), f"the control file wins: {Residency._paused(r)}")
with open(flags.PATH, "w") as f:
    json.dump({"K31_BULK_RES_PAUSE": ""}, f)
os.utime(flags.PATH, ns=(1, 1))
flags.refresh()
check(Residency._paused(r) == (), f"an empty value in the control file: {Residency._paused(r)}")
src = inspect.getsource(Residency._tick)
check('0 if "swaps" in pause else min(4, int(self.credit.max()))' in src, "promotion swaps gated")
check('0 if "bank" in pause else min(4, int(self.bcredit.max()))' in src, "bank refills gated")
check('0 if "feed" in pause else min(2, int(self.fcredit.max()))' in src, "band feed gated")
check('if self.feed_bjobs and "feed" not in pause' in src, "feed refills gated")
check(src.index("self.credit = np.minimum") < src.index('"swaps" in pause'), "the swap credit accrues before the gate")
for f in fails:
    print("  FAIL", f)
print(f"BULK PAUSE CPU TEST: {'PASS' if not fails else 'FAIL'}")
sys.exit(1 if fails else 0)
