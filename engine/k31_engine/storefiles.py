"""Whether the record store holds every record the engine needs to rebuild the experts in GPU memory without the
official checkpoint (K31_EXACT_SRC=store): its layout.json, in a format the engine reads (hi2-k2, which every shipped
profile needs, or hi2-k1) and the profile asks for (K31_REC_FMT), and for every MoE layer a hi2 file and a lo2 file
that hold all 896 records. Only layout.json and file sizes are read (one stat per file, no record), so the check takes
milliseconds. k31.sh runs it before it starts anything, and the engine runs it again before it binds the rows.
Python's standard library only, so it runs on the host as well:

    python3 -I storefiles.py HI2_DIR [--format hi2-k2] [--layers 1-92]

prints one line and exits 0 when the store is complete, else a plain-language message that names the fix (exit 1).
"""
import json
import os
import sys

LAYERS = range(1, 93)                 # Kimi K3.1 Pro's MoE layers (store/build_store.py --layers 1-92)
FORMATS = ("hi2-k2", "hi2-k1")        # k31_engine/recfmt.py
GET = "download it from Hugging Face (chronarion/Kimi-K3.1-Pro-derpk31pro, README: Getting started)"


def _gb(n: int) -> str:
    return f"{n / 1e9:.2f} GB"


def _span(layers: list) -> str:
    """[1, 2, 3, 7] -> 'L01-L03, L07'"""
    out, i = [], 0
    while i < len(layers):
        j = i
        while j + 1 < len(layers) and layers[j + 1] == layers[j] + 1:
            j += 1
        out.append(f"L{layers[i]:02d}" + (f"-L{layers[j]:02d}" if j > i else ""))
        i = j + 1
    return ", ".join(out[:6]) + (", ..." if len(out) > 6 else "")


def problems(store: str, layers=LAYERS, want: str = "") -> tuple:
    """(message, summary): message is "" when the store is in a format the engine reads (and `want`, the profile's
    K31_REC_FMT, when set) and every layer's hi2 and lo2 files hold all their records, else what is wrong and how to fix
    it; summary describes a complete store in a few words."""
    lay_path = os.path.join(store, "layout.json")
    try:
        with open(lay_path) as f:
            lay = json.load(f)
        experts, rec = int(lay["experts"]), int(lay["record_bytes"])
        lo2_rec = int(lay.get("lo2_record_bytes", rec))         # a lo2 record keeps the hi2-k1 layout
        fmt = lay.get("format", "hi2-k1")
    except (OSError, ValueError, KeyError, TypeError) as ex:
        why = "there is no layout.json" if isinstance(ex, FileNotFoundError) else f"its layout.json is unreadable ({ex})"
        return (f"HI2_DIR={store} is not a complete record store: {why}. Point HI2_DIR at the store/ folder of the "
                f"record store, or {GET}."), ""
    if fmt not in FORMATS:
        return (f"HI2_DIR={store} holds records of the format {fmt!r}, which this engine does not read (it reads "
                f"{' and '.join(FORMATS)}): {GET}, or build it from the official checkpoint with "
                f"engine/store/run_build_store.sh --format hi2-k2."), ""
    if want and fmt != want:
        fix = (f"{GET}, or convert yours with engine/store/convert_store.py (README: Upgrading from 1.1)"
               if want == "hi2-k2" else f"point HI2_DIR at a {want} record store")
        return (f"HI2_DIR={store} is a {fmt} record store, but this profile's maps are sized for {want} (K31_REC_FMT; "
                f"every shipped profile needs hi2-k2, the store with packed scale factors): {fix}."), ""
    layers = sorted(int(x) for x in layers)
    gone, short = {"hi2": [], "lo2": []}, []
    total = 0
    for L in layers:
        for ext, size in (("hi2", rec), ("lo2", lo2_rec)):
            p = os.path.join(store, f"L{L:02d}.{ext}")
            try:
                have = os.stat(p).st_size
            except OSError:
                gone[ext].append(L)
                continue
            total += have
            if have < experts * size:
                short.append(f"L{L:02d}.{ext} ({_gb(have)} of {_gb(experts * size)})")
    if not (gone["hi2"] or gone["lo2"] or short):
        return "", f"{len(layers)} layers, {fmt}, hi2 + lo2 records complete, {total / 1e12:.2f} TB"
    what = []
    for ext in ("hi2", "lo2"):
        if gone[ext]:
            what.append(f"no {ext} file for {len(gone[ext])} of {len(layers)} layers ({_span(gone[ext])})")
    if short:
        what.append(f"{len(short)} {'file is' if len(short) == 1 else 'files are'} shorter than "
                    f"{'its' if len(short) == 1 else 'their'} {experts} records: "
                    + ", ".join(short[:4]) + (", ..." if len(short) > 4 else ""))
    parts = "lo2" if not gone["hi2"] and all(".lo2 " in x for x in short) else "hi2,lo2"
    return (f"The record store in {store} lacks records the engine needs to rebuild the experts in GPU memory without "
            f"the official checkpoint: {'; '.join(what)}. A download that stopped part way: run the same hf download "
            f"again, it fetches only what is missing. A store you built yourself: write them from the official "
            f"checkpoint with engine/store/run_build_store.sh --format {fmt} --parts {parts}, or have the engine read "
            f"those experts from the checkpoint instead: set NATIVE to it in config.env and leave K31_EXACT_SRC "
            f"unset."), ""


def main() -> int:
    args, layers, want = sys.argv[1:], LAYERS, ""
    while len(args) >= 3 and args[-2] in ("--layers", "--format"):
        if args[-2] == "--layers":
            lo, _, hi = args[-1].partition("-")
            layers = range(int(lo), int(hi or lo) + 1)
        else:
            want = args[-1]
        args = args[:-2]
    if len(args) != 1:
        print("usage: storefiles.py HI2_DIR [--format hi2-k2] [--layers 1-92]")
        return 2
    msg, summary = problems(args[0], layers, want)
    print(msg or summary)
    return 1 if msg else 0


if __name__ == "__main__":
    sys.exit(main())
