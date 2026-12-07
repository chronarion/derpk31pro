"""CPU checks of K (1.6: designs C1 and C3 as a compile-time build; k31_engine/k31x.py, overlay/megamoe_k31_k):
  0. The switch: the K build's impls header without its K blocks (the lines from "// K>> K31_MM_K" to "// <<K") is
     overlay/megamoe_k31's (v1.4's) byte for byte, and its scheduler header is v1.4's; every block is closed and
     non-empty, and the v1.4 lines a block replaces sit between an "#if 0" that ends one block and an "#endif" that
     starts the next. The plain headers are v1.4's (md5 of the v1.4 tag's files) and carry no K text.
  1. Constants and layout: the K header's k31x namespace (magic, flags, block offset, clone offset, control bit, SM
     slots) = k31x.py's; k31x::Ext compiled for the host (g++) from the header's own text: magic at 0, flags at 4.
  2. The writer: k31x.write (magic, flags; only C1 / C3 bits), env_flags from K31_MM_ALLT / K31_MM_FEW_COMBINE.
  3. sf6rows.attach on CPU tensors: without the flags the clone table and control word 11 are v1.4's (no room, no bit);
     with them the table has the block (magic, flags) and the bit is set.
  4. k31x.header_check refuses the plain headers and takes the K build.
  python3 tests/test_k_cpu.py      (in the image, no GPU)
"""
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import torch  # noqa: E402

from k31_engine import k31x  # noqa: E402

PLAIN = os.path.join(HERE, "..", "overlay", "megamoe_k31", "include", "deep_gemm")
KINC = os.path.join(HERE, "..", "overlay", "megamoe_k31_k", "include", "deep_gemm")
IMPLS, SCHED = "impls/sm100_fp8_fp4_mega_moe_situ.cuh", "scheduler/mega_moe.cuh"
V14_MD5 = {IMPLS: "aa5f4890840c4e7c1969f2579aa1af77", SCHED: "75ca42645442335bdd21f66d9917c2d3"}   # tag v1.4's
BEGIN, END = "// K>> K31_MM_K", "// <<K"
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def strip_k(text):
    """(the text without its K blocks, the blocks' line lists); raises on an unclosed or nested block"""
    out, blocks, cur = [], [], None
    for line in text.splitlines(keepends=True):
        s = line.strip()
        if s == BEGIN:
            assert cur is None, "nested K block"
            cur = []
            continue
        if s == END:
            assert cur is not None, "K block end without a start"
            blocks.append(cur)
            cur = None
            continue
        if cur is None:
            out.append(line)
        else:
            cur.append(line)
    assert cur is None, "unclosed K block"
    return "".join(out), blocks


def t_switch():
    ktext, ptext = open(os.path.join(KINC, IMPLS)).read(), open(os.path.join(PLAIN, IMPLS)).read()
    try:
        text, blocks = strip_k(ktext)
        ok = text == ptext and blocks and min(len(b) for b in blocks) > 0
    except AssertionError as e:
        ok, blocks = False, [str(e)]
    check(f"{IMPLS}: the K build without its K blocks = overlay/megamoe_k31's (v1.4's), byte for byte", ok,
          f"({len(blocks)} blocks, {sum(len(b) for b in blocks)} lines)")
    # the replaced lines: a block whose last line is "#if 0" hides the v1.4 lines up to the next block, which starts with
    # "#endif"; no other #if 0 / #endif in a block and no preprocessor line among the hidden ones
    hidden, bad, n_rep, cur = False, [], 0, None
    for i, line in enumerate(ktext.splitlines()):
        s = line.strip()
        if s == BEGIN:
            cur = []
            continue
        if s == END:
            body = [x.strip() for x in cur]
            if body and body[0] == "#endif":
                if not hidden:
                    bad.append(i)
                hidden = False
                n_rep += 1
            if body and body[-1] == "#if 0":
                if hidden or len(body) == 1 and body[0] == "#endif":
                    bad.append(i)
                hidden = True
            if any(x in ("#if 0", "#endif") for x in body[1:-1]) or (len(body) > 1 and body[0] == "#if 0") or \
                    (len(body) > 1 and body[-1] == "#endif"):
                bad.append(i)
            cur = None
            continue
        if cur is not None:
            cur.append(line)
        elif hidden and s.startswith("#"):
            bad.append(i)
    check("the K blocks' #if 0 / #endif pairs: each hides v1.4 lines between two blocks", not bad and not hidden and
          n_rep > 0, f"({n_rep} replaced places; bad lines {bad[:5]})")
    kmd5 = {r: hashlib.md5(open(os.path.join(KINC, r), "rb").read()).hexdigest() for r in (IMPLS, SCHED)}
    pmd5 = {r: hashlib.md5(open(os.path.join(PLAIN, r), "rb").read()).hexdigest() for r in (IMPLS, SCHED)}
    ok = all(pmd5[r].startswith(V14_MD5[r]) for r in (IMPLS, SCHED)) and kmd5[SCHED] == pmd5[SCHED]
    ok &= not any(t in ptext for t in (BEGIN, "k31x", "K31_MM_K"))
    check("the plain headers are v1.4's (md5) without K text; the K build's scheduler header is v1.4's", ok,
          f"(plain {pmd5[IMPLS][:12]} / {pmd5[SCHED][:12]})")


def t_layout():
    h = open(os.path.join(KINC, IMPLS)).read()
    ns = h[h.index("namespace k31x {"):h.index("}  // namespace k31x")]

    def const(name):
        m = re.search(rf"\b{name} = (0x[0-9a-fA-F]+|[0-9]+)u?\b", ns)
        return int(m.group(1), 0) if m else None
    m_off = re.search(r"kOffset = 160ull \* 4 \* 128 \+ 4 \* 128 \+ 128;", ns)
    got = {"kMagic": const("kMagic"), "kAllt": const("kAllt"), "kFewCombine": const("kFewCombine"),
           "kDescOffset": const("kDescOffset"), "kMaxSMs": const("kMaxSMs"), "kCtlBit": const("kCtlBit")}
    want = {"kMagic": k31x.MAGIC, "kAllt": k31x.ALLT, "kFewCombine": k31x.FEW_COMBINE, "kDescOffset": k31x.DESC_OFFSET,
            "kMaxSMs": k31x.MAX_SMS, "kCtlBit": k31x.CTL_BIT}
    check("the K header's k31x constants = k31x.py's (magic, flags, clone offset, SM slots, control bit, block offset)",
          got == want and m_off is not None and k31x.OFFSET == 160 * 4 * 128 + 4 * 128 + 128, f"({got})")
    st = re.search(r"struct Ext \{.*?\};", ns, re.S).group(0)
    src = "#include <cstdint>\n#include <cstddef>\n#include <cstdio>\n" + st + \
        '\nint main() { printf("%zu %zu %zu\\n", offsetof(Ext, magic), offsetof(Ext, flags), sizeof(Ext)); }\n'
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "e.cpp"), "w").write(src)
        r = subprocess.run(["g++", "-o", os.path.join(d, "e"), os.path.join(d, "e.cpp")], capture_output=True, text=True)
        out = subprocess.run([os.path.join(d, "e")], capture_output=True, text=True).stdout.split() if r.returncode == 0 else []
    ok = out[:2] == [str(k31x.FIELDS["magic"][0]), str(k31x.FIELDS["flags"][0])] and out and \
        int(out[2]) <= k31x.DESC_OFFSET
    check("k31x::Ext (host g++ from the header's text): magic at 0, flags at 4, the fields before the clone slots", ok,
          f"(offsets / size {out}; {r.stderr[:200] if r.returncode else ''})")


def t_writer():
    tbl = torch.full((k31x.OFFSET + k31x.EXT_BYTES,), 0x5A, dtype=torch.uint8)
    k31x.write(tbl, k31x.ALLT | k31x.FEW_COMBINE | 0x4 | 0x8)
    blk = k31x.block(tbl)
    ok = k31x._get(blk, "magic") == k31x.MAGIC and k31x._get(blk, "flags") == 3 and int(blk[8:].sum()) == 0
    ok &= int(tbl[:k31x.OFFSET].ne(0x5A).sum()) == 0
    env = {}
    for a, f in (("0", "0"), ("1", "0"), ("0", "1"), ("1", "1")):
        os.environ["K31_MM_ALLT"], os.environ["K31_MM_FEW_COMBINE"] = a, f
        env[(a, f)] = k31x.env_flags()
    os.environ.pop("K31_MM_ALLT")
    os.environ.pop("K31_MM_FEW_COMBINE")
    ok &= env == {("0", "0"): 0, ("1", "0"): 1, ("0", "1"): 2, ("1", "1"): 3}
    check("k31x.write: magic and the C1 / C3 bits only (A2 / C2 bits dropped), the rest of the block zero, the table "
          "before it untouched; env_flags from the two variables", ok, f"({env})")


def t_attach():
    from k31_engine import sf6, sf6rows
    res = {}
    for flags in ("", "ALLT", "FEW_COMBINE", "BOTH"):
        for k in ("K31_MM_ALLT", "K31_MM_FEW_COMBINE"):
            os.environ.pop(k, None)
        if flags in ("ALLT", "BOTH"):
            os.environ["K31_MM_ALLT"] = "1"
        if flags in ("FEW_COMBINE", "BOTH"):
            os.environ["K31_MM_FEW_COMBINE"] = "1"
        mod = types.SimpleNamespace(_kernel_kwargs={})
        rows = 3
        # uncoded scale tensors' shapes as the module has them (N, KB) and coded banks of the right row size
        mod.w13_weight_scale = torch.zeros((rows, 2 * 3072, 3584 // 32), dtype=torch.uint8)
        mod.w2_weight_scale = torch.zeros((rows, 3584, 3072 // 32), dtype=torch.uint8)
        c13 = torch.zeros((rows, sf6rows.row_bytes(mod.w13_weight_scale)), dtype=torch.uint8)
        c2 = torch.zeros((rows, sf6rows.row_bytes(mod.w2_weight_scale)), dtype=torch.uint8)
        saved = (sf6.span, sf6.write_tail)
        tails = []
        try:
            sf6.span = lambda c, r, shape, stride: torch.zeros(shape, dtype=torch.uint8)
            sf6.write_tail = lambda t, *a: tails.append(t.numel())
            sf6rows.attach(mod, c13, c2)
        finally:
            sf6.span, sf6.write_tail = saved
        buf, tbl = mod._k31_sf6_ctl
        res[flags] = (tbl.numel(), int(buf[11]) & k31x.CTL_BIT, tails[0],
                      (k31x._get(k31x.block(tbl), "magic"), k31x._get(k31x.block(tbl), "flags"))
                      if tbl.numel() >= k31x.OFFSET + k31x.EXT_BYTES else None)
    for k in ("K31_MM_ALLT", "K31_MM_FEW_COMBINE"):
        os.environ.pop(k, None)
    base = sf6.CLONE_BYTES + sf6.TAIL_BYTES
    ok = res[""] == (base, 0, sf6.TAIL_BYTES, None)
    ok &= all(res[f] == (base + k31x.EXT_BYTES, k31x.CTL_BIT, sf6.TAIL_BYTES, (k31x.MAGIC, v))
              for f, v in (("ALLT", 1), ("FEW_COMBINE", 2), ("BOTH", 3)))
    check("sf6rows.attach: without the flags v1.4's table (clone + tail) and control word 11; with C1 / C3 / both the "
          "block after the tail (magic, flags) and the control bit", ok, f"({res})")


def t_header():
    ok = True
    try:
        k31x.header_check(PLAIN)
        ok = False
    except RuntimeError:
        pass
    try:
        p = k31x.header_check(KINC)
        ok &= p.endswith(IMPLS)
    except RuntimeError as e:
        ok = False
        print(e)
    check("k31x.header_check: refuses the plain (v1.4) headers, takes the K build", ok)


t_switch()
t_layout()
t_writer()
t_attach()
t_header()
print(f"K CPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}", flush=True)
sys.exit(1 if fails else 0)
