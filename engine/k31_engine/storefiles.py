"""Whether the record store holds every record the engine needs to rebuild the experts in GPU memory without the
official checkpoint (K31_EXACT_SRC=store): its layout.json, and for every MoE layer a hi2 file and a lo2 file that
hold all 896 records. Only file sizes are looked at (one stat per file, no record is read), so the check takes
milliseconds. k31.sh runs it before it starts anything, and the engine runs it again before it binds the rows.
Python's standard library only, so it runs on the host as well:

    python3 -I storefiles.py HI2_DIR [--layers 1-92]

prints one line and exits 0 when the store is complete, else a plain-language message that names the fix (exit 1).
"""
import json
import os
import sys

LAYERS = range(1, 93)                 # Kimi K3.1 Pro's MoE layers (store/build_store.py --layers 1-92)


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


def problems(store: str, layers=LAYERS) -> tuple:
    """(message, summary): message is "" when every layer's hi2 and lo2 files hold all their records, else what is
    missing and how to fix it; summary describes a complete store in a few words."""
    lay_path = os.path.join(store, "layout.json")
    try:
        with open(lay_path) as f:
            lay = json.load(f)
        experts, rec = int(lay["experts"]), int(lay["record_bytes"])
        lo2_rec = int(lay.get("lo2_record_bytes", rec))         # a lo2 record keeps the hi2-k1 layout
        fmt = lay.get("format", "hi2-k1")
    except (OSError, ValueError, KeyError, TypeError) as ex:
        why = "there is no layout.json" if isinstance(ex, FileNotFoundError) else f"its layout.json is unreadable ({ex})"
        return (f"HI2_DIR={store} is not a complete record store: {why}. Build the record store from the official "
                f"checkpoint with engine/store/run_build_store.sh --format hi2-k2, or point HI2_DIR at it."), ""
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
            f"the official checkpoint: {'; '.join(what)}. Write them from the official checkpoint with "
            f"engine/store/run_build_store.sh --format {fmt} --parts {parts} (with NATIVE set to the checkpoint), "
            f"or have the engine read those experts from the checkpoint instead: set NATIVE to it in config.env "
            f"and leave K31_EXACT_SRC unset."), ""


def main() -> int:
    args = sys.argv[1:]
    layers = LAYERS
    if len(args) == 3 and args[1] == "--layers":
        lo, _, hi = args[2].partition("-")
        layers = range(int(lo), int(hi or lo) + 1)
        args = args[:1]
    if len(args) != 1:
        print("usage: storefiles.py HI2_DIR [--layers 1-92]")
        return 2
    msg, summary = problems(args[0], layers)
    print(msg or summary)
    return 1 if msg else 0


if __name__ == "__main__":
    sys.exit(main())
