"""Images through a running server (engine/k31.sh up with VISION=1): ten requests whose answers can be checked. Runs in
the vLLM image (PIL; the diagram below is one of the image's own files), on the host's network, against the server's
URL; CPU only.

  python3 -I tools/vision/vtest.py --url http://127.0.0.1:8113 [--out FILE.json] [--cases a,b,...]

The images are drawn here, the same every run (one is a diagram that ships with vLLM): a scene, a bar chart, a
screenshot with an error code, an invoice, two digits in two images, a follow-up turn about an earlier image, a large
image with small writing, a transparent one, a tiny one, the diagram. Each request asks for a short answer
(reasoning_effort none, temperature 0) and passes if the answer holds the expected words; every answer is kept in
--out for a person to read. --stress N: N requests at once, each with its own 4000x3000 image, each answer checked;
--mem-cmd (a command printing the GPU memory used, in MiB) is sampled meanwhile and its peak reported.
Last line: "VISION TEST: PASS" or "VISION TEST: FAIL (...)".
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw, ImageFont

DIAGRAM = "/usr/local/lib/python3.12/dist-packages/vllm/distributed/kv_transfer/disagg_prefill_workflow.jpg"


def font(size: int):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def data_url(im: Image.Image, fmt: str = "PNG") -> str:
    out = io.BytesIO()
    im.save(out, format=fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(out.getvalue()).decode()


def scene():
    im = Image.new("RGB", (640, 480), (135, 190, 235))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 330, 640, 480), fill=(60, 150, 60))
    d.ellipse((470, 50, 570, 150), fill=(220, 30, 30))
    d.rectangle((150, 230, 330, 380), fill=(140, 90, 50))
    d.polygon([(130, 230), (240, 150), (350, 230)], fill=(90, 50, 30))
    return im


def chart():
    im = Image.new("RGB", (640, 480), "white")
    d = ImageDraw.Draw(im)
    d.text((180, 15), "Sales by region", fill="black", font=font(28))
    for i, (name, v) in enumerate((("North", 30), ("South", 75), ("East", 50), ("West", 20))):
        x = 70 + i * 140
        d.rectangle((x, 420 - v * 4, x + 90, 420), fill=(40, 80, 160))
        d.text((x + 10, 430), name, fill="black", font=font(22))
        d.text((x + 25, 390 - v * 4), str(v), fill="black", font=font(20))
    d.line((50, 420, 620, 420), fill="black", width=2)
    return im


def screenshot():
    im = Image.new("RGB", (800, 500), (30, 30, 30))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 800, 36), fill=(200, 200, 200))
    d.text((12, 6), "Terminal - deploy.log", fill="black", font=font(20))
    lines = ["$ ./deploy.sh production", "pulling image ... done", "starting service ... done",
             "health check: GET /status", "ERROR 503: service unavailable", "rolling back to the previous release"]
    for i, t in enumerate(lines):
        d.text((16, 60 + i * 34), t, fill=(255, 90, 90) if "ERROR" in t else (220, 220, 220), font=font(22))
    return im


def invoice():
    im = Image.new("RGB", (850, 1100), "white")
    d = ImageDraw.Draw(im)
    d.text((60, 50), "INVOICE 4827", fill="black", font=font(40))
    d.text((60, 120), "Billed to: Harbour Supplies Ltd., 12 Quay Street", fill="black", font=font(22))
    rows = [("Item", "Qty", "Price"), ("Rope, 50 m", "4", "$300.00"), ("Anchor, 20 kg", "1", "$650.00"),
            ("Paint, 5 l", "6", "$300.00")]
    for i, (a, b, c) in enumerate(rows):
        y = 220 + i * 50
        d.text((60, y), a, fill="black", font=font(24))
        d.text((520, y), b, fill="black", font=font(24))
        d.text((640, y), c, fill="black", font=font(24))
    d.line((60, 480, 790, 480), fill="black", width=2)
    d.text((60, 500), "Total due: $1,250.00", fill="black", font=font(30))
    d.text((60, 560), "Payment within 30 days.", fill="black", font=font(22))
    return im


def digit(n: str):
    im = Image.new("RGB", (300, 300), "white")
    ImageDraw.Draw(im).text((90, 30), n, fill="black", font=font(220))
    return im


def triangle():
    im = Image.new("RGB", (400, 400), "white")
    ImageDraw.Draw(im).polygon([(200, 60), (340, 330), (60, 330)], fill=(30, 60, 220))
    return im


def large(code: str = "K31-PRO-7", shift: int = 0):
    im = Image.new("RGB", (4000, 3000), (245, 245, 240))
    d = ImageDraw.Draw(im)
    for i in range(12):
        d.ellipse((300 + i * 280, 900 + shift, 500 + i * 280, 1100 + shift), outline=(120, 120, 120), width=6)
    d.text((3000, 2750), f"the code is {code}", fill="black", font=font(56))
    return im


def transparent():
    im = Image.new("RGBA", (400, 300), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((110, 80), "OK", fill=(0, 0, 0, 255), font=font(140))
    return im


def tiny():
    return Image.new("RGB", (24, 24), (20, 180, 40))


def img(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


def txt(t: str) -> dict:
    return {"type": "text", "text": t}


def cases() -> list:
    """(name, messages, words the answer must hold: each item is a word or a tuple of alternatives)."""
    c = [
        ("scene", [{"role": "user", "content": [img(data_url(scene())), txt(
            "What color is the circle in the sky? Answer in one word.")]}], [("red",)]),
        ("chart", [{"role": "user", "content": [img(data_url(chart())), txt(
            "Which region has the tallest bar? Answer with its name only.")]}], [("south",)]),
        ("screenshot", [{"role": "user", "content": [img(data_url(screenshot())), txt(
            "What error code does this screenshot show? Answer with the number only.")]}], [("503",)]),
        ("invoice", [{"role": "user", "content": [img(data_url(invoice())), txt(
            "What is the total due on this invoice? Answer with the amount only.")]}], [("1,250", "1250")]),
        ("two-images", [{"role": "user", "content": [img(data_url(digit("7"))), img(data_url(digit("5"))), txt(
            "Each of the two images shows one number. What is their sum? Answer with the number only.")]}], [("12",)]),
        ("follow-up", [{"role": "user", "content": [img(data_url(triangle())), txt(
            "What shape is in this image? Answer in one word.")]},
            {"role": "assistant", "content": "Triangle."},
            {"role": "user", "content": "And what color was it? Answer in one word."}], [("blue",)]),
        ("large", [{"role": "user", "content": [img(data_url(large())), txt(
            "Somewhere in this image a code is written in small letters. What is it? Answer with the code only.")]}],
         [("k31",), ("7",)]),
        ("transparent", [{"role": "user", "content": [img(data_url(transparent())), txt(
            "What word is written in this image? Answer with the word only.")]}], [("ok",)]),
        ("tiny", [{"role": "user", "content": [img(data_url(tiny())), txt(
            "What color is this image? Answer in one word.")]}], [("green",)]),
    ]
    if os.path.exists(DIAGRAM):
        c.append(("diagram", [{"role": "user", "content": [img(data_url(Image.open(DIAGRAM).convert("RGB"), "JPEG")), txt(
            "This diagram shows how a language model's serving is split into two stages. Name the two stages.")]}],
            [("prefill", "pre-fill"), ("decode", "decoding")]))
    return c


def post(url: str, body: dict, timeout: float = 600) -> tuple:
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read()), time.time() - t0
    except urllib.error.HTTPError as ex:
        return ex.code, {"error": ex.read().decode(errors="replace")[:500]}, time.time() - t0
    except Exception as ex:                                  # noqa: BLE001
        return 0, {"error": f"{type(ex).__name__}: {ex}"}, time.time() - t0


def stress(a) -> tuple:
    """--stress N: N requests at once, each with a different 4000x3000 image (its own code, so the encoder computes
    every one: no two share an encoder cache entry), each answer checked for its code; --mem-cmd sampled every 0.5 s
    meanwhile (the peak of every number it prints: one a station)."""
    import subprocess
    import threading
    codes = [f"K31-{i + 1}{chr(65 + i)}{(i * 7) % 10}" for i in range(a.stress)]
    bodies = [{"model": a.model, "max_tokens": a.max_tokens, "temperature": 0, "reasoning_effort": "none",
               "messages": [{"role": "user", "content": [img(data_url(large(c, 40 * i))), txt(
                   "Somewhere in this image a code is written in small letters. What is it? Answer with the code only.")]}]}
              for i, c in enumerate(codes)]
    peak, stop = [], threading.Event()

    def sample():
        while not stop.is_set():
            try:
                out = subprocess.run(a.mem_cmd, shell=True, stdout=subprocess.PIPE, timeout=10).stdout.decode()
                vals = [int(x) for x in out.split()]
                if not peak:
                    peak.extend(vals)
                else:
                    peak[:] = [max(p, v) for p, v in zip(peak, vals)] + vals[len(peak):]
            except (subprocess.SubprocessError, ValueError):
                pass
            stop.wait(0.5)
    res = [None] * len(bodies)

    def one(i):
        res[i] = post(a.url, bodies[i])
    th = threading.Thread(target=sample, daemon=True) if a.mem_cmd else None
    if th:
        th.start()
    t0 = time.time()
    ws = [threading.Thread(target=one, args=(i,)) for i in range(len(bodies))]
    for w in ws:
        w.start()
    for w in ws:
        w.join()
    dt = time.time() - t0
    stop.set()
    if th:
        th.join(15)
    right = 0
    for (st, j, _), c in zip(res, codes):
        ans = ((j.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        right += st == 200 and c.lower() in ans.lower()
    ok = all(r[0] == 200 for r in res) and right == len(codes)
    line = (f"{len(codes)} requests at once, each with its own 4000x3000 image: {sum(r[0] == 200 for r in res)} answered, "
            f"{right} with their own code, {dt:.1f} s in all" + (f"; GPU memory used at the peak: {', '.join(map(str, peak))} MiB"
                                                                if peak else ""))
    return ok, line, {"answered": sum(r[0] == 200 for r in res), "right": right, "seconds": round(dt, 1), "peak_mib": peak,
                      "answers": [((j.get("choices") or [{}])[0].get("message") or {}).get("content") for _, j, _ in res]}


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://127.0.0.1:8113")
    ap.add_argument("--model", default="kimi-k3.1-pro")
    ap.add_argument("--out", default="")
    ap.add_argument("--cases", default="")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--stress", type=int, default=0, help="N requests at once, each with its own 4000x3000 image")
    ap.add_argument("--mem-cmd", default="", help="a command printing GPU memory used (MiB), sampled during the stress")
    a = ap.parse_args(argv)
    want = set(a.cases.split(",")) - {""}
    report, fails = {"cases": []}, []
    for name, msgs, words in cases():
        if want and name not in want:
            continue
        body = {"model": a.model, "messages": msgs, "max_tokens": a.max_tokens, "temperature": 0,
                "reasoning_effort": "none"}
        st, j, dt = post(a.url, body)
        ans = ((j.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        low = ans.lower()
        ok = st == 200 and all(any(w in low for w in alt) for alt in words)
        u = j.get("usage") or {}
        report["cases"].append({"name": name, "status": st, "ok": ok, "answer": ans, "seconds": round(dt, 2),
                                "prompt_tokens": u.get("prompt_tokens"), "error": j.get("error")})
        print(f"{'PASS' if ok else 'FAIL'} {name:12s} {st} {dt:6.1f} s, {u.get('prompt_tokens', '?')} prompt tokens: "
              f"{(ans or str(j.get('error')))[:120]!r}", flush=True)
        if not ok:
            fails.append(name)
    if a.stress:
        ok, line, st = stress(a)
        report["stress"] = st
        print(f"{'PASS' if ok else 'FAIL'} stress: {line}", flush=True)
        if not ok:
            fails.append("stress")
    report["fails"] = fails
    if a.out:
        with open(a.out, "w") as f:
            json.dump(report, f, indent=1)
    print("VISION TEST: PASS" if not fails else f"VISION TEST: FAIL ({', '.join(fails)})", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
