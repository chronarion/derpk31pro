"""tools/vision/vtest.py (the image test's requests and checks) against a stand-in server, on the CPU (in the image: PIL).
The stand-in answers each question as a working model would, or wrongly on request. Checked: every case's request
carries its images as data URLs and asks for a short answer; right answers pass, wrong ones fail by name.
   python3 engine/tests/test_vtest_cpu.py          ("VTEST CPU: ALL PASS")"""
import base64
import io
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
VTEST = os.path.join(HERE, "..", "..", "tools", "vision", "vtest.py")
BAD = []
ANSWERS = {"circle": "Red.", "tallest": "South", "error code": "503", "total due": "$1,250.00", "sum": "12",
           "color was it": "Blue.", "code is written": "K31-PRO-7", "word is written": "OK", "color is this": "Green",
           "two stages": "Prefill and decode."}


def check(ok, text):
    print(("PASS  " if ok else "FAIL  ") + text, flush=True)
    if not ok:
        BAD.append(text)


class State:
    wrong = set()
    by_image = {}                                            # (the stress case: an image's code, by its data URL)
    seen = []


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, d):
        b = json.dumps(d).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        State.seen.append(d)
        q = " ".join(p["text"] if isinstance(p, dict) and p.get("type") == "text" else p if isinstance(p, str) else ""
                     for m in d["messages"] for p in (m["content"] if isinstance(m["content"], list) else [m["content"]]))
        urls = [p["image_url"]["url"] for m in d["messages"] if isinstance(m["content"], list) for p in m["content"]
                if isinstance(p, dict) and p.get("type") == "image_url"]
        ans = next((State.by_image[u] for u in urls if u in State.by_image), None) \
            or next((v for k, v in ANSWERS.items() if k in q), "I do not know.")
        key = next((k for k in ANSWERS if k in q), "")
        if key in State.wrong:
            ans = "Purple."
        self.reply(200, {"choices": [{"message": {"content": ans}}], "usage": {"prompt_tokens": 100}})


def run(*args):
    r = subprocess.run([sys.executable, "-I", VTEST, "--url", URL] + list(args), stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=300)
    return r.returncode, r.stdout.decode()


srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{srv.server_address[1]}"
rc, out = run()
n = len([d for d in State.seen])
check(rc == 0 and out.strip().endswith("VISION TEST: PASS") and out.count("\nPASS ") + out.startswith("PASS ") >= 10,
      f"right answers: PASS ({n} requests)")
imgs = [p["image_url"]["url"] for d in State.seen for m in d["messages"] if isinstance(m["content"], list)
        for p in m["content"] if p.get("type") == "image_url"]
sizes = [Image.open(io.BytesIO(base64.b64decode(u.split(",", 1)[1]))).size for u in imgs]
check(all(u.startswith("data:image/") for u in imgs) and (4000, 3000) in sizes and (24, 24) in sizes and len(imgs) >= 11,
      f"{len(imgs)} images, as data URLs, from 24x24 to 4000x3000 pixels")
check(all(d.get("reasoning_effort") == "none" and d.get("temperature") == 0 and d.get("max_tokens") for d in State.seen),
      "every request asks for a short, plain answer")
State.wrong = {"tallest", "sum"}
rc, out = run("--cases", "chart,two-images,scene")
check(rc == 1 and "FAIL (chart, two-images)" in out, f"wrong answers: FAIL by name "
      f"({out.strip().splitlines()[-1]})")
# the stress case: three requests at once, each with its own large image, each answered with its own code
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "vision"))
import vtest as V  # noqa: E402
State.wrong = set()
codes = [f"K31-{i + 1}{chr(65 + i)}{(i * 7) % 10}" for i in range(3)]
State.by_image = {V.data_url(V.large(c, 40 * i)): c for i, c in enumerate(codes)}
rc, out = run("--cases", "none", "--stress", "3", "--mem-cmd", "echo 1000")
check(rc == 0 and "PASS stress: 3 requests at once" in out and "3 answered, 3 with their own code" in out
      and "peak: 1000 MiB" in out, "--stress 3: three large images at once, each answer its own code, the memory command's peak")
State.by_image = {}
rc, out = run("--cases", "none", "--stress", "2")
check(rc == 1 and "FAIL stress" in out and "0 with their own code" in out, "--stress with wrong codes: FAIL")
print("VTEST CPU: ALL PASS" if not BAD else f"VTEST CPU: FAIL {BAD}")
sys.exit(1 if BAD else 0)
