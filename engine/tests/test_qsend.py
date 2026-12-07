"""K31_BAND_QSEND (1.5, A1): the band send's variants against 1.4's band_qsend, on the GB300 alone (no sidecar, no RTX:
the mailbox is a fresh /dev/shm file nobody serves; nothing waits for results).

  1. Bytes. For T = 1, 2, 5, 8 rows and random calls (resident, band and other picks; rows over a wide range of
     magnitudes, a zero block, a row of tiny values), a capped call (8 experts), a call with the row prior (B1) and a
     call without band experts, each variant of the new library (QSEND_LIB: 0 = band_qsend, 1 = rows through shared
     memory and 16-byte stores, 2 = one bulk copy per row) writes the request slot (call header, padding, rows), the
     door's tag, the state block (all but its timer), the stats and the served flags exactly as 1.4's library
     (QSEND_REF) does.
  2. Time. CUDA graphs of R sends (T = 5 rows, ~12 band experts, PDL on as in the engine) per variant and the
     reference, quiet GPU: microseconds per send (QSEND time lines).
  3. Steps (QSEND_STAMPS: the same source built with -DK31_QSEND_STAMPS). 200 eager sends per variant (T = 5); the
     GB300 timer's medians after each send's start: plan done, rows quantized (variants 1 / 2), stores issued,
     stores visible, tag published (QSEND stamps lines).
  4. S1 (1.5, variant 3: the plan before the send's wait; a library that exports rtxband_fused_s1): the send's PDL
     predecessor lets it start at once and writes its ids, weights and rows only after a delay (the library's test
     writer), so the plan is made from the old inputs first; eagerly and in a CUDA graph: the slot, door, state,
     stats and served flags equal 1.4's send of the new inputs, and the re-check made the plan again (replans > 0).
Variants checked: 0, 1, 2 and, with S1 in the library, 3 (QSEND_VARIANTS overrides, e.g. "0 3").
Env: QSEND_LIB (default /engine/band/librtxband_fused_v4q.so), QSEND_REF (default /engine/band/librtxband_fused_v4.so),
QSEND_STAMPS (default /work/t15/librtxband_fused_stamps.so; empty: skip 3), GBLIB (default /engine/band). Exit code 0 =
every byte check passed (times and stamps are reported, not judged).
"""
import ctypes
import os
import statistics
import sys

import numpy as np
import torch

os.environ.setdefault("K31_PDL", "1")             # fast.env's setting: the band kernels launch with PDL
sys.path.insert(0, "/engine")
from k31_engine import band  # noqa: E402

LIB = os.environ.get("QSEND_LIB", "/engine/band/librtxband_fused_v4q.so")
REF = os.environ.get("QSEND_REF", "/engine/band/librtxband_fused_v4.so")
STAMPS = os.environ.get("QSEND_STAMPS", "/work/t15/librtxband_fused_stamps.so")
GBLIB = os.environ.get("GBLIB", "/engine/band")
SEG = f"/dev/shm/k31band-qstest-{os.getpid()}"
H, MAXT, NSLOT = band.H, band.MAXT, band.NSLOT
OFF_REQ, REQ_BYTES, REQ_ROWS, ROW_IN = 4096, 32768, 1024, 3584 + 112
OFF_DOOR, DOOR_REQ = 128, 8
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def make_seg():
    with open(SEG, "wb") as f:
        f.write(b"RTXBAND1")
        f.truncate(band.SEG_BYTES)


def fused(lib, gb):
    f = band.Fused(lib, gb)
    if hasattr(f.lib, "rtxband_fused_qsend_v"):
        f.lib.rtxband_fused_qsend_v.argtypes = [ctypes.POINTER(band._Fused), ctypes.c_void_p, ctypes.c_int]
    return f


def case(g, T, n_band=12, tiny=False, zero_block=False):
    """One call: ids / weights [T][16], the maps (105 resident, 118 band experts), the latent rows."""
    perm = torch.randperm(896, generator=g)
    resident, banded = perm[:105], perm[105:223]
    row_map = torch.full((896,), -1, dtype=torch.int32)
    row_map[resident] = torch.arange(105, dtype=torch.int32)
    band_map = torch.full((896,), -1, dtype=torch.int32)
    band_map[banded] = torch.randperm(118, generator=g).int()
    ids = torch.empty(T, 16, dtype=torch.int32)
    pool_b = banded[torch.randperm(118, generator=g)[:max(n_band, 1)]]
    for t in range(T):
        nb = 0 if n_band == 0 else min(16, int(torch.randint(max(1, n_band // 2), n_band + 1, (1,), generator=g)))
        pick_b = pool_b[torch.randperm(len(pool_b), generator=g)[:nb]]
        rest = perm[torch.randperm(896, generator=g)]
        rest = rest[~torch.isin(rest, pick_b)][:16 - len(pick_b)]
        row = torch.cat([pick_b, rest])
        ids[t] = row[torch.randperm(16, generator=g)].int()
    w = torch.rand(T, 16, generator=g).sort(dim=1, descending=True).values.float()
    w[0, 1] = w[0, 0]                                 # a tie in weight (broken by the lower id)
    scale = torch.exp2(torch.randint(-20, 12, (T, H // 32, 1), generator=g).float())
    x = (torch.randn(T, H // 32, 32, generator=g) * scale).reshape(T, H)
    if zero_block:
        x[0, 64:96] = 0.0
    if tiny:
        x[-1] = torch.randn(H, generator=g) * 1e-30
    return ids, w, row_map, band_map, x.bfloat16()


def snapshot(gb, T):
    seq = int(gb.st[0].item())
    s = seq % NSLOT
    o = OFF_REQ + s * REQ_BYTES
    slot = bytes(gb.u8[o:o + REQ_ROWS + T * ROW_IN])
    door = int(gb.u64[(OFF_DOOR + DOOR_REQ) // 8 + s])
    st = gb.st[:15].cpu().tolist()                    # the state block without its timer (t_pub, word 15)
    return slot, door, st


def send(f, variant, gb, dev, c, cap=None, prior=None, seq0=1000):
    ids, w, row_map, band_map, x = (t.to(dev) for t in c)
    T = ids.shape[0]
    gb.st.zero_()
    gb.st[0] = seq0
    gb.u8[OFF_REQ:OFF_REQ + NSLOT * REQ_BYTES] = 0
    gb.u8[OFF_DOOR:OFF_DOOR + 64] = 0
    stats = torch.zeros(3, dtype=torch.int32, device=dev)
    served = torch.full((T * 16,), 7, dtype=torch.int32, device=dev)
    f.set_prior(prior, graphs_only=False)
    f.qsend_v = variant
    torch.cuda.synchronize()
    f.qsend(ids, w, row_map, band_map, x, stats, layer=37, cap=cap, served=served)
    torch.cuda.synchronize()
    slot, door, st = snapshot(gb, T)
    return slot, door, st, stats.cpu().tolist(), served.cpu().tolist()


def timed(f, variant, gb, dev, c, R=32, replays=40):
    ids, w, row_map, band_map, x = (t.to(dev) for t in c)
    stats = torch.zeros(3, dtype=torch.int32, device=dev)
    served = torch.zeros(ids.numel(), dtype=torch.int32, device=dev)
    f.set_prior(None)
    f.qsend_v = variant
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            f.qsend(ids, w, row_map, band_map, x, stats, layer=37, served=served)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(R):
            f.qsend(ids, w, row_map, band_map, x, stats, layer=37, served=served)
    graph.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(replays):
        graph.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1e3 / (replays * R)


def stamps(lib_path, gb, dev, c, n=200):
    f = fused(lib_path, gb)
    lib = f.lib
    lib.rtxband_fused_stamps.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    ring, pts = ctypes.c_int(), ctypes.c_int()
    buf = np.zeros(3 * 256 * 8, dtype=np.uint64)
    lib.rtxband_fused_stamps(buf.ctypes.data, ctypes.byref(ring), ctypes.byref(pts))     # clear
    ids, w, row_map, band_map, x = (t.to(dev) for t in c)
    stats = torch.zeros(3, dtype=torch.int32, device=dev)
    served = torch.zeros(ids.numel(), dtype=torch.int32, device=dev)
    out = {}
    for v in (0, 1, 2):
        f.qsend_v = v
        for _ in range(n):
            f.qsend(ids, w, row_map, band_map, x, stats, layer=37, served=served)
        torch.cuda.synchronize()
        rc = lib.rtxband_fused_stamps(buf.ctypes.data, ctypes.byref(ring), ctypes.byref(pts))
        assert rc == 0, f"stamps copy failed ({rc})"
        a = buf.reshape(3, ring.value, pts.value)[v].astype(np.int64)
        a = a[a[:, 0] > 0][16:]                          # the first sends warm up
        med = []
        for p in range(1, 6):
            d = a[:, p] - a[:, 0]
            d = d[a[:, p] > 0]
            med.append(f"{statistics.median(d.tolist()) / 1e3:.2f}" if len(d) else "-")
        out[v] = med
        print(f"QSEND stamps v{v} (us after start, medians of {len(a)}): plan {med[0]}, quantized {med[1]}, "
              f"issued {med[2]}, visible {med[3]}, tag {med[4]}", flush=True)
    return out


def race(new, ref, gb, dev, g, T, graph=False, trials=6, delay_ns=40000):
    """S1 with a PDL predecessor that writes the send's inputs after letting it start: (bad trials, replans)."""
    lib = new.lib
    lib.rtxband_fused_test_writer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_ulonglong,
                                              ctypes.c_void_p]
    lib.rtxband_fused_s1_replans.restype = ctypes.c_uint
    off_w, off_x = 4 * T * 16, ((8 * T * 16 + 127) // 128) * 128
    nbytes = off_x + 2 * T * H

    def pack(c):
        ids, w, row_map, band_map, x = c
        b = torch.zeros(nbytes, dtype=torch.uint8)
        b[:off_w].view(torch.int32).copy_(ids.reshape(-1))
        b[off_w:2 * off_w].view(torch.float32).copy_(w.reshape(-1))
        b[off_x:].view(torch.bfloat16).copy_(x.reshape(-1))
        return b.to(dev)
    bad, n = 0, 0
    lib.rtxband_fused_s1_replans()
    for k in range(trials):
        old, cur = case(g, T, n_band=8), case(g, T, n_band=8 + k)
        row_map, band_map = cur[2].to(dev), cur[3].to(dev)
        want = send(ref, 0, gb, dev, (cur[0], cur[1], cur[2], cur[3], cur[4]))
        live, staged, stale = pack(old), pack(cur), pack(old)
        ids = live[:off_w].view(torch.int32).view(T, 16)
        w = live[off_w:2 * off_w].view(torch.float32).view(T, 16)
        x = live[off_x:].view(torch.bfloat16).view(T, H)
        stats = torch.zeros(3, dtype=torch.int32, device=dev)
        served = torch.full((T * 16,), 7, dtype=torch.int32, device=dev)
        new.set_prior(None)
        new.qsend_v = 3

        def step():
            live.copy_(stale)
            lib.rtxband_fused_test_writer(live.data_ptr(), staged.data_ptr(), nbytes, delay_ns,
                                          ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
            new.qsend(ids, w, row_map, band_map, x, stats, layer=37, served=served)
        gb.st.zero_()
        gb.st[0] = 1000
        gb.u8[OFF_REQ:OFF_REQ + NSLOT * REQ_BYTES] = 0
        gb.u8[OFF_DOOR:OFF_DOOR + 64] = 0
        torch.cuda.synchronize()
        if graph:
            s_ = torch.cuda.Stream()
            s_.wait_stream(torch.cuda.current_stream())
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr, stream=s_):
                step()
            torch.cuda.synchronize()
            gb.st.zero_()
            gb.st[0] = 1000
            gb.u8[OFF_REQ:OFF_REQ + NSLOT * REQ_BYTES] = 0
            gb.u8[OFF_DOOR:OFF_DOOR + 64] = 0
            stats.zero_()
            served.fill_(7)
            torch.cuda.synchronize()
            gr.replay()
        else:
            step()
        torch.cuda.synchronize()
        slot, door, st = snapshot(gb, T)
        got = (slot, door, st, stats.cpu().tolist(), served.cpu().tolist())
        n += 1
        if got != want:
            bad += 1
            print(f"  race T={T} trial {k}{' graph' if graph else ''}: differs in "
                  f"{[nm for nm, a, b in zip(('slot', 'door', 'state', 'stats', 'served'), want, got) if a != b]}")
    return bad, n, int(lib.rtxband_fused_s1_replans())


def main():
    dev = torch.device("cuda")
    torch.zeros(1, device=dev)
    print("device", torch.cuda.get_device_name(0), "| lib", LIB, "| ref", REF, flush=True)
    make_seg()
    try:
        gb = band.Gb(os.path.join(GBLIB, "librtxband_gb300.so"), SEG, dev, timeout_us=1000)
        ref, new = fused(REF, gb), fused(LIB, gb)
        check("variants exported", hasattr(new.lib, "rtxband_fused_qsend_v"), LIB)
        g = torch.Generator().manual_seed(15)
        cases = []
        for T in (1, 2, 5, 8):
            for k in range(3):
                cases.append((f"T={T} #{k}", case(g, T, n_band=4 + 4 * k, zero_block=k == 1, tiny=k == 2), None, None))
        c5 = case(g, 5, n_band=12)
        cases.append(("T=5 cap 8", c5, 8, None))
        cases.append(("T=5 prior", c5, None, [1.0, 0.69, 0.43, 0.24, 0.14]))
        cases.append(("T=3 no band expert", case(g, 3, n_band=0), None, None))
        print(f"QSEND cases {len(cases)}", flush=True)
        want = {}
        for name, c, cap, prior in cases:
            if name.endswith("no band expert"):
                ids, w, row_map, band_map, x = c
                band_map[:] = -1                       # nothing on the band: the send sends nothing
            want[name] = send(ref, 0, gb, dev, c, cap, prior)
        variants = [int(v) for v in os.environ.get("QSEND_VARIANTS", "").split()] or \
            ([0, 1, 2, 3] if hasattr(new.lib, "rtxband_fused_s1") else [0, 1, 2])
        print(f"QSEND variants {variants}", flush=True)
        for v in variants:                             # variant by variant: a fault in one leaves the earlier complete
            for name, c, cap, prior in cases:
                got = send(new, v, gb, dev, c, cap, prior)
                w0 = want[name]
                diff = [k for k, a, b in zip(("slot", "door", "state", "stats", "served"), w0, got) if a != b]
                nb = sum(x != y for x, y in zip(w0[0], got[0]))
                detail = f"(door {w0[1]:#x}, {w0[3][0]} served picks)" if not diff else \
                    f"differs: {diff}, {nb} slot bytes"
                check(f"bytes {name} v{v}", not diff, detail)
        T5 = case(g, 5, n_band=12)
        t_ref = timed(ref, 0, gb, dev, T5)
        times = {v: timed(new, v, gb, dev, T5) for v in variants}
        print(f"QSEND time T=5 (us per send, graphs of 32, PDL): 1.4 lib {t_ref:.2f} | " +
              " | ".join(f"v{v} {times[v]:.2f}" for v in variants), flush=True)
        for T in (1, 8):
            cT = case(g, T, n_band=12)
            print(f"QSEND time T={T}: " + " | ".join(f"v{v} {timed(new, v, gb, dev, cT):.2f}" for v in variants),
                  flush=True)
        if 3 in variants:
            for T in (1, 5, 8):
                for graph in (False, True):
                    bad, n, rp = race(new, ref, gb, dev, g, T, graph=graph)
                    check(f"S1 race T={T}{' (graph)' if graph else ''}: a PDL predecessor writes the inputs after the "
                          f"send started; the bytes are 1.4's for the new inputs", bad == 0 and rp > 0,
                          f"({n} trials, {bad} differ, {rp} plans made again after the wait)")
        if STAMPS and os.path.exists(STAMPS):
            stamps(STAMPS, gb, dev, T5)
        else:
            print(f"QSEND stamps skipped (no {STAMPS})", flush=True)
    finally:
        for p in (SEG,):
            try:
                os.unlink(p)
            except OSError:
                pass
    print("RESULT", "PASS" if not fails else f"FAIL {fails}", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
