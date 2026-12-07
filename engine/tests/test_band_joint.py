"""K31_BAND_J's kernels (rtxband_fused.cu band_qsend_joint / band_finish_joint) on the GB300 against today's fused
send and finish (band_qsend / band_finish_bf16, one call at a time), on a fake mailbox in pinned host memory (no RTX):
  1. Sends, B = 1..4 verify blocks of 5 rows (and 3 + 7), calls without band picks in some batches (all four in one),
     the send's variants 0 / 1 / 2 (K31_BAND_QSEND), with and without the prior: call j's request slot
     (seq0 + 1 + j) % 4 holds the bytes today's send of that block alone writes (work list and rows), its door and
     jtags[j] are make_tag(seq0 + 1 + j, layer, T), an empty call publishes nothing and has jtags 0, the doors went out
     in seq order (publish times), the served flags (by row) and the stats equal today's, the state's seq ends at
     seq0 + B, its tag at the last call's and the tickets at 0.
  2. Finishes on fake results (rows, status added / error / empty flag, a missing result = timeout, the service down),
     with msum + rstd (v4), rstd alone and neither: out and the RMSNorm statistic bit for bit against the library's
     band_finish_bf16 of each block in turn (its tag in the state; both add the statistic's partial sums in a fixed
     order since 1.6), the statuses per block and the state's counters (added, timeouts, errors, empty, down, lost, idx)
     equal.
  3. Deadlines as today's finishes one after the other: call j's 60-us window opens when call j - 1 is done, so with
     every result missing call j gives up ~60 (j + 1) us after the finish started and an empty call takes no window
     (GPU time: the host queues everything behind a GPU sleep first).
  4. One graph of [joint send, joint finish] replayed: the same request bytes, tags and state as eagerly.
  With S1 in the library (rtxband_fused_s1): section 1 also for variant 3 (band_qsend_joint_s1), and 1b: S1's joint
  send after a PDL predecessor that writes every call's inputs only after letting the send start (the plans are made
  from the old inputs first and again after the wait): today's bytes for the new inputs, eagerly and in a graph.
  python3 tests/test_band_joint.py   (GB300 alone; K31_BAND_FUSED_LIB = the joint build, default
  /engine/band/librtxband_fused_j.so; BJ_S1=0: J alone (variants 0-2, sections 2-4), BJ_S1=only: S1 alone (variant 3, 1b))
Exit 0 and "BAND JOINT TEST: PASS".
"""
import ctypes
import os
import sys
import types

os.environ.setdefault("K31_PDL", "1")
sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
import torch  # noqa: E402

from k31_engine import band  # noqa: E402

dev = torch.device("cuda")
LIB = os.environ.get("K31_BAND_FUSED_LIB", "/engine/band/librtxband_fused_j.so")
LIB = LIB if LIB.startswith("/") else os.path.join("/engine/band", LIB)
H, ROW_IN = band.H, 3584 + 112
OFF_DOOR_REQ, OFF_RUNNING = 128 + 8, 256
OFF_REQ, REQ_BYTES, REQ_CALL, REQ_ROWS, CALL_BYTES = 4096, 32768, 0, 1024, 608
OFF_RES, RES_BYTES, RES_TAG, RES_STATUS, RES_ROWS = 4096 + 4 * 32768, 131072, 0, 8, 128
W_SEQ, W_TAG, W_IDX, W_STATUS, W_TPUB = 0, 1, 2, 4, 15
COUNTERS = {"idx": 2, "n_added": 8, "n_timeout": 9, "n_error": 10, "n_empty": 11, "n_down": 12, "n_lost": 14}
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def make_tag(seq, layer, rows):
    return (seq << 16) | ((layer & 0xFF) << 8) | (rows & 0xFF)


seg_h = torch.zeros(band.SEG_BYTES, dtype=torch.uint8, pin_memory=True)
u64 = seg_h.view(torch.int64)
st = torch.zeros(20, dtype=torch.int64, device=dev)
gbs = types.SimpleNamespace(seg=seg_h.data_ptr(), st=st, timeout_ns=60_000)
fz = band.Fused(LIB, gbs)
assert fz.has_joint, f"{LIB} has no joint kernels"
fz.lib.rtxband_fused_qsend_v.argtypes = [ctypes.POINTER(band._Fused), ctypes.c_void_p, ctypes.c_int]
jbuf = band.joint_buffers(dev)
g = torch.Generator(device="cpu").manual_seed(16)
perm = torch.randperm(896, generator=g)
row_map = torch.full((896,), -1, dtype=torch.int32)
row_map[perm[:300]] = torch.arange(300, dtype=torch.int32)            # resident
band_map = torch.full((896,), -1, dtype=torch.int32)
band_map[perm[300:540]] = torch.arange(240, dtype=torch.int32)         # in the band
row_map, band_map = row_map.to(dev), band_map.to(dev)
no_band = torch.cat([perm[:300], perm[540:]])                          # resident or cut: no band work


def picks(T, empty=False):
    pool = no_band if empty else torch.arange(896)
    ids = torch.stack([pool[torch.randperm(len(pool), generator=g)[:16]] for _ in range(T)]).int()
    return ids.to(dev), torch.rand(T, 16, generator=g).float().to(dev)


def reset_seg(running=1):
    seg_h.zero_()
    u64[OFF_RUNNING // 8] = running


def slot_bytes(seq, T):
    o = OFF_REQ + (seq % 4) * REQ_BYTES
    return seg_h[o + REQ_CALL:o + CALL_BYTES].clone(), seg_h[o + REQ_ROWS:o + REQ_ROWS + T * ROW_IN].clone()


def door(seq):
    return int(u64[(OFF_DOOR_REQ + 8 * (seq % 4)) // 8])


# ---------------------------------------------------------------------------------------------------- 1. sends
bad_send, n_send = [], 0
CASES = (([5], [], False), ([5, 5], [], True), ([5, 5], [1], False), ([5, 5, 5], [0], True), ([5, 5, 5, 5], [], False),
         ([5, 5, 5, 5], [2], True), ([3, 7], [], False), ([5, 5, 5, 5], [0, 1, 2, 3], False), ([8, 1, 4], [], True))
# BJ_S1: 1 (default) J and S1, 0 J alone (variants 0-2, sections 2-4), only S1 alone (variant 3 and 1b), so that a
# window can gate J's arms and S1's on separate runs
BJ_S1 = os.environ.get("BJ_S1", "1")
VARIANTS = ((3,) if BJ_S1 == "only" else (0, 1, 2, 3) if BJ_S1 == "1" else (0, 1, 2)) if fz.has_s1 else (0, 1, 2)
assert BJ_S1 != "only" or fz.has_s1, f"BJ_S1=only: {LIB} has no S1 send"
for variant in VARIANTS:
    fz.qsend_v = variant
    for rep in range(3):
        for sizes, empties, prior in CASES:
            fz.set_prior([1.0, 0.69, 0.43, 0.24, 0.14] if prior else None, graphs_only=False)
            blocks = []
            for k, T in enumerate(sizes):
                ids, w = picks(T, k in empties)
                blocks.append((ids, w, (torch.randn(T, H, generator=g) * 2).to(torch.bfloat16).to(dev)))
            nt, B = sum(sizes), len(sizes)
            seq0 = 5000 + 101 * variant + 13 * rep + nt
            # today: one send per block, each call's bytes read right after its send
            st.zero_()
            st[W_SEQ] = seq0
            reset_seg()
            ref, ref_served = [], torch.zeros(nt, 16, dtype=torch.int32, device=dev)
            stats0 = torch.zeros(3, dtype=torch.int32, device=dev)
            r0 = 0
            fz.qsend_v = 0                                # the reference is today's send (band_qsend) for every variant
            for ids, w, x in blocks:
                T = ids.shape[0]
                fz.qsend(ids, w, row_map, band_map, x, stats0, layer=21, cap=12, served=ref_served[r0:r0 + T])
                torch.cuda.synchronize()
                tag = int(st[W_TAG])
                ref.append(slot_bytes(tag >> 16, T) if tag else None)
                r0 += T
            fz.qsend_v = variant
            # J: one launch
            st.zero_()
            st[W_SEQ] = seq0
            reset_seg()
            jbuf["tags"].fill_(-1)
            jbuf["tpub"].fill_(-1)
            served = torch.full((nt, 16), -1, dtype=torch.int32, device=dev)
            stats1 = torch.zeros(3, dtype=torch.int32, device=dev)
            jb, r0 = [], 0
            for ids, w, x in blocks:
                T = ids.shape[0]
                jb.append((ids, w, x, served[r0:r0 + T]))
                r0 += T
            fz.qsend_joint(jb, row_map, band_map, stats1, 21, jbuf, cap=12)
            torch.cuda.synchronize()
            tags, tpub = jbuf["tags"].tolist(), jbuf["tpub"].tolist()
            n_send += 1
            why = []
            if int(st[W_SEQ]) != seq0 + B or int(st[W_TAG]) != tags[B - 1] or jbuf["count"].tolist() != [0, 0, 0, 0]:
                why.append(f"state seq {int(st[W_SEQ])} tag {int(st[W_TAG])} count {jbuf['count'].tolist()}")
            pub = [tp for tp, t in zip(tpub[:B], tags[:B]) if t != 0]
            if int(st[W_TPUB]) != (max(pub) if pub else 0) or pub != sorted(pub):
                why.append(f"publish times {tpub[:B]} (state {int(st[W_TPUB])})")
            if not torch.equal(served, ref_served) or not torch.equal(stats0, stats1):
                why.append(f"served / stats {stats0.tolist()} vs {stats1.tolist()}")
            for k, (ids, w, x) in enumerate(blocks):
                T, seq = ids.shape[0], seq0 + 1 + k
                if ref[k] is None:
                    if tags[k] != 0 or door(seq) != 0 or tpub[k] != 0:
                        why.append(f"call {k} empty: tag {tags[k]} door {door(seq)} tpub {tpub[k]}")
                else:
                    call, rows = slot_bytes(seq, T)
                    if tags[k] != make_tag(seq, 21, T) or door(seq) != tags[k] or tpub[k] <= 0:
                        why.append(f"call {k}: tag {tags[k]} door {door(seq)} tpub {tpub[k]}")
                    if not torch.equal(call, ref[k][0]) or not torch.equal(rows, ref[k][1]):
                        why.append(f"call {k}: request bytes differ ({int((call != ref[k][0]).sum())} work list, "
                                   f"{int((rows != ref[k][1]).sum())} rows)")
            if why:
                bad_send.append((variant, sizes, empties, prior, why[:3]))
for variant in VARIANTS:                              # one line per variant: J's arms use 0, S1's 3
    bad_v = [b for b in bad_send if b[0] == variant]
    check(f"joint send v{variant} = today's send per call: work list and rows in slot seq0 + 1 + j, tags and doors, "
          "empty calls publish nothing, doors in seq order, served flags by row, stats, the state's seq / tag / t_pub, "
          "tickets cleared (B 1-4, prior on / off)", not bad_v, f"({n_send // len(VARIANTS)} batches; differ: {bad_v[:3]})")
fz.set_prior(None)
fz.qsend_v = 0


# ------------------------------------------------------------------------------------- 1b. S1's joint send under PDL
def joint_race(sizes, graph, delay_ns=40000):
    """S1's joint send whose PDL predecessor writes every call's ids, weights and rows after letting it start:
    (differences, replans). The reference: today's sends of the new inputs, one call at a time."""
    lib = fz.lib
    lib.rtxband_fused_test_writer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_ulonglong,
                                              ctypes.c_void_p]
    lib.rtxband_fused_s1_replans.restype = ctypes.c_uint
    offs, o = [], 0
    for T in sizes:                                   # per call: ids, weights, rows (128-byte aligned pieces)
        a = o
        b = a + ((4 * T * 16 + 127) // 128) * 128
        c_ = b + ((4 * T * 16 + 127) // 128) * 128
        o = c_ + ((2 * T * H + 127) // 128) * 128
        offs.append((a, b, c_))
    nbytes = o

    def pack(calls):
        buf = torch.zeros(nbytes, dtype=torch.uint8, device=dev)
        for (a, b, c_), (ids, w, x) in zip(offs, calls):
            T = ids.shape[0]
            buf[a:a + 4 * T * 16].view(torch.int32).copy_(ids.reshape(-1))
            buf[b:b + 4 * T * 16].view(torch.float32).copy_(w.reshape(-1))
            buf[c_:c_ + 2 * T * H].view(torch.bfloat16).copy_(x.reshape(-1))
        return buf
    mk = lambda: [(*picks(T), (torch.randn(T, H, generator=g) * 2).to(torch.bfloat16).to(dev)) for T in sizes]
    old, cur = mk(), mk()
    nt, B = sum(sizes), len(sizes)
    seq0 = 7000 + 11 * nt
    st.zero_()
    st[W_SEQ] = seq0
    reset_seg()
    ref, ref_served, r0 = [], torch.zeros(nt, 16, dtype=torch.int32, device=dev), 0
    stats0 = torch.zeros(3, dtype=torch.int32, device=dev)
    fz.qsend_v = 0
    for ids, w, x in cur:
        T = ids.shape[0]
        fz.qsend(ids, w, row_map, band_map, x, stats0, layer=21, cap=12, served=ref_served[r0:r0 + T])
        torch.cuda.synchronize()
        tag = int(st[W_TAG])
        ref.append(slot_bytes(tag >> 16, T) if tag else None)
        r0 += T
    live, staged, stale = pack(old), pack(cur), pack(old)
    views, r0 = [], 0
    served = torch.full((nt, 16), -1, dtype=torch.int32, device=dev)
    for (a, b, c_), T in zip(offs, sizes):
        views.append((live[a:a + 4 * T * 16].view(torch.int32).view(T, 16),
                      live[b:b + 4 * T * 16].view(torch.float32).view(T, 16),
                      live[c_:c_ + 2 * T * H].view(torch.bfloat16).view(T, H), served[r0:r0 + T]))
        r0 += T
    stats1 = torch.zeros(3, dtype=torch.int32, device=dev)
    fz.qsend_v = 3

    def step():
        live.copy_(stale)
        lib.rtxband_fused_test_writer(live.data_ptr(), staged.data_ptr(), nbytes, delay_ns,
                                      ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        fz.qsend_joint(views, row_map, band_map, stats1, 21, jbuf, cap=12)

    def fresh():
        st.zero_()
        st[W_SEQ] = seq0
        reset_seg()
        stats1.zero_()
        served.fill_(-1)
        torch.cuda.synchronize()
    lib.rtxband_fused_s1_replans()
    fresh()
    if graph:
        s_ = torch.cuda.Stream()
        s_.wait_stream(torch.cuda.current_stream())
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=s_):
            step()
        fresh()
        gr.replay()
    else:
        step()
    torch.cuda.synchronize()
    fz.qsend_v = 0
    why = []
    if not torch.equal(served, ref_served) or not torch.equal(stats0, stats1):
        why.append("served / stats")
    tags = jbuf["tags"].tolist()
    for k, T in enumerate(sizes):
        seq = seq0 + 1 + k
        if ref[k] is None:
            if tags[k] != 0:
                why.append(f"call {k}: tag {tags[k]} for an empty call")
        elif tags[k] != make_tag(seq, 21, T) or slot_bytes(seq, T)[0].ne(ref[k][0]).any() or \
                slot_bytes(seq, T)[1].ne(ref[k][1]).any():
            why.append(f"call {k}: tag or request bytes")
    if int(st[W_SEQ]) != seq0 + B or jbuf["count"].tolist() != [0, 0, 0, 0]:
        why.append("state / tickets")
    return why, int(lib.rtxband_fused_s1_replans())


if fz.has_s1 and BJ_S1 != "0":
    bad_r, rp_all = [], 0
    for sizes in ((5,), (5, 5), (5, 5, 5, 5), (3, 8, 1)):
        for graph in (False, True):
            why, rp = joint_race(sizes, graph)
            rp_all += rp
            if why or rp == 0:
                bad_r.append((sizes, graph, why[:2], rp))
    check("S1's joint send under PDL: the predecessor writes every call's inputs after the send started; each call's "
          "request bytes, tag, served flags and stats are today's for the new inputs, and the re-check made the plans "
          "again (eager and in a graph, B 1-4)", not bad_r, f"({rp_all} plans made again; differ: {bad_r[:3]})")

if BJ_S1 != "only":                                   # sections 2-4: J's finish, deadlines, graph
    # ---------------------------------------------------------------------------------------------------- 2. finishes
    bad_fin, n_fin = [], 0
    KINDS = (["added"], ["added", "added"], ["added", "empty-tag", "added"], ["error", "added", "empty-flag", "added"],
             ["added", "timeout"], ["timeout", "added", "added", "timeout"], ["down", "down"], ["empty-tag"] * 4)
    for kinds in KINDS:
        nb, T = len(kinds), 5
        nt = nb * T
        reset_seg(running=0 if "down" in kinds else 1)
        seq0 = 9000 + 7 * nb
        tags = []
        for k, kind in enumerate(kinds):
            seq = seq0 + 1 + k
            tag = 0 if kind == "empty-tag" else make_tag(seq, 33, T)
            tags.append(tag)
            o = OFF_RES + (seq % 4) * RES_BYTES
            if kind in ("added", "error", "empty-flag"):
                u64[(o + RES_TAG) // 8] = tag
                u64[(o + RES_STATUS) // 8] = {"added": 0, "error": 1, "empty-flag": 2}[kind]
            rows = torch.randn(T, H, generator=g).float()
            seg_h[o + RES_ROWS:o + RES_ROWS + rows.numel() * 4].view(torch.float32).copy_(rows.view(-1))
        out0 = (torch.randn(nt, H, generator=g) * 0.3).to(torch.bfloat16).to(dev)
        msum = (torch.randn(nt, H, generator=g) * 0.05).float().to(dev)
        for mode in ("v4", "rstd", "plain"):
            use_m, use_r = mode == "v4", mode != "plain"
            # today: one finish per call after the other, its tag in the state (the hook's tag copy)
            st.zero_()
            st[W_SEQ] = seq0 + nb
            o1 = out0.clone()
            r1 = torch.full((nt,), float("nan"), device=dev)
            st_t = []
            for k in range(nb):
                st[W_TAG] = tags[k]
                fz.finish(o1[k * T:(k + 1) * T], msum=msum[k * T:(k + 1) * T] if use_m else None,
                          rstd=r1[k * T:] if use_r else None, eps=1e-6)
                torch.cuda.synchronize()
                st_t.append(int(st[W_STATUS]))
            cnt0 = st.cpu().clone()
            # J: one launch, call j's tag from jbuf; publish time 1 ns (long past): the start-relative bound rules
            st.zero_()
            st[W_SEQ] = seq0 + nb
            jbuf["tags"].copy_(torch.tensor(tags + [0] * (4 - nb), dtype=torch.int64))
            jbuf["tpub"].fill_(1)
            jbuf["status"].fill_(-1)
            o2 = out0.clone()
            r2 = torch.full((nt,), float("nan"), device=dev)
            fz.finish_joint([(o2[k * T:(k + 1) * T], msum[k * T:(k + 1) * T] if use_m else None,
                              r2[k * T:(k + 1) * T] if use_r else None) for k in range(nb)], jbuf, eps=1e-6)
            torch.cuda.synchronize()
            cnt1 = st.cpu().clone()
            n_fin += 1
            why = []
            if not torch.equal(o1.view(torch.int16), o2.view(torch.int16)):
                why.append(f"out: {int((o1.view(torch.int16) != o2.view(torch.int16)).sum())} differ")
            if use_r and not torch.equal(r1.view(torch.int32), r2.view(torch.int32)):
                why.append("rstd differs")
            if jbuf["status"][:nb].tolist() != st_t:
                why.append(f"statuses {st_t} vs {jbuf['status'][:nb].tolist()}")
            for name, wd in COUNTERS.items():
                if int(cnt0[wd]) != int(cnt1[wd]):
                    why.append(f"{name} {int(cnt0[wd])} vs {int(cnt1[wd])}")
            if why:
                bad_fin.append((kinds, mode, why[:3]))
    check("joint finish = today's finishes one after the other: rows (+ cut-mean sums), RMSNorm statistics, statuses "
          "per call and the state's counters (added / timeout / error / empty / down / lost / idx)", not bad_fin,
          f"({n_fin} batches; differ: {bad_fin[:3]})")


    # ---------------------------------------------------------------------------------------------------- 3. deadlines
    # Today's finishes run one after the other: call j's 60-us window opens when call j - 1's finish is done. The joint
    # finish keeps that (no call gives up earlier than today's would): with every result missing, call j gives up about
    # 60 (j + 1) us after the finish started; an empty call takes no window. The GPU sleeps first, so the host has
    # queued the send, the finish and the events before the GPU reaches them: the spans are GPU time, not launch gaps.
    def timed_batch(kinds) -> tuple:
        """A batch of calls ("miss": sent, its result never comes; "empty": no band pick): (statuses, the finish's span
        in us from the event right before it)."""
        reset_seg()
        st.zero_()
        st[W_SEQ] = 100
        b = []
        for kd in kinds:
            ids, w = picks(5, kd == "empty")
            b.append((ids, w, torch.randn(5, H, generator=g).to(torch.bfloat16).to(dev), None))
        o3 = torch.zeros(5 * len(kinds), H, dtype=torch.bfloat16, device=dev)
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        torch.cuda._sleep(2_000_000)                     # ~1 ms of GPU: everything below is queued behind it
        fz.qsend_joint(b, row_map, band_map, None, 3, jbuf)
        ev0.record()
        fz.finish_joint([(o3[5 * k:5 * k + 5], None, None) for k in range(len(kinds))], jbuf)
        ev1.record()
        torch.cuda.synchronize()
        return jbuf["status"][:len(kinds)].tolist(), ev0.elapsed_time(ev1) * 1000

    # (kinds, statuses, span bounds in us: today's chain of 60-us windows, plus launch / exit slack)
    DL = ((["miss"], [1], (58, 85)), (["miss", "miss"], [1, 1], (118, 150)), (["empty", "miss"], [3, 1], (58, 85)),
          (["miss", "miss", "miss"], [1, 1, 1], (178, 215)), (["miss", "empty", "miss"], [1, 3, 1], (118, 150)),
          (["empty", "empty", "miss", "miss"], [3, 3, 1, 1], (118, 150)))
    res3, ok3 = [], True
    for kinds, want, (lo, hi) in DL:
        sts, us = min((timed_batch(kinds) for _ in range(3)), key=lambda r: r[1])
        ok = sts == want and lo <= us < hi and jbuf["count"].tolist() == [0, 0, 0, 0] and \
            jbuf["done"].tolist() == [0, 0, 0, 0]
        ok3 &= ok
        res3.append(f"{'/'.join(kinds)}: {sts} {us:.0f} us{'' if ok else ' (want ' + str(want) + f' in [{lo}, {hi}))'}")
    check("deadlines as today's finishes one after the other: with every result missing call j gives up ~60 (j + 1) "
          "us after the finish started, an empty call takes no window; tickets and done times cleared", ok3,
          "(" + "; ".join(res3) + ")")

    # ---------------------------------------------------------------------------------------------------- 4. a graph
    reset_seg()
    gblocks = []
    for k in range(3):
        ids, w = picks(5, k == 1)
        gblocks.append((ids, w, torch.randn(5, H, generator=g).to(torch.bfloat16).to(dev)))
    served = torch.zeros(15, 16, dtype=torch.int32, device=dev)
    outg = torch.zeros(15, H, dtype=torch.bfloat16, device=dev)


    def step():
        fz.qsend_joint([(i, w_, x_, served[5 * k:5 * k + 5]) for k, (i, w_, x_) in enumerate(gblocks)], row_map, band_map,
                       None, 9, jbuf)
        fz.finish_joint([(outg[5 * k:5 * k + 5], None, None) for k in range(3)], jbuf, timeout_us=5)


    def fresh():
        reset_seg()
        st.zero_()
        st[W_SEQ] = 300
        served.zero_()
        jbuf["tags"].zero_()


    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    fresh()
    with torch.cuda.stream(s):
        step()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    eager = (seg_h[OFF_REQ:OFF_REQ + 4 * REQ_BYTES].clone(), jbuf["tags"][:3].clone(), served.clone(), int(st[W_SEQ]),
             seg_h[128:192].clone())
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        step()
    fresh()
    gr.replay()
    torch.cuda.synchronize()
    ok4 = torch.equal(seg_h[OFF_REQ:OFF_REQ + 4 * REQ_BYTES], eager[0]) and torch.equal(jbuf["tags"][:3], eager[1])
    ok4 &= torch.equal(served, eager[2]) and int(st[W_SEQ]) == eager[3] == 303 and torch.equal(seg_h[128:192], eager[4])
    ok4 &= int(jbuf["tags"][1]) == 0 and jbuf["count"].tolist() == [0, 0, 0, 0]
    check("a graph of [joint send, joint finish]: the same request bytes, doors, tags, served flags and state as eagerly",
          ok4)
print(f"BAND JOINT TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}", flush=True)
sys.exit(1 if fails else 0)
