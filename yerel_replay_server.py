"""YEREL REPLAY SUNUCUSU — test/THYZ_2026_Online_Yarisma oturumunu offline oynatir.

Amac: main.py'yi SUNUCUYA BAGLANMADAN, gercek oturum kareleri + gercek 7 referansla
calistirmak. Boylece (1) tum pipeline offline calisiyor mu, (2) saf hesaplama suresi
(internet degiskeni yok), (3) uc gorev de cikti uretiyor mu — hepsi gorulur.

NOT: denied karelerde GT=NaN (gercek sunucu vermemis), o yuzden Gorev 2 KONUM HATASI
bu veriyle olculemez (onun icin gorev_2_verisi CSV'si kullanilir). Bu bir FONKSIYONEL
ve SURE testidir, puanlama testi degil.

KULLANIM (2 terminal, venv aktif):
  # Terminal 1 (paket kokunde):
  python yerel_replay_server.py

  # Terminal 2: .env'i YEDEKLE ve localhost'a cevir, sonra:
  #   config/.env icinde:  EVALUATION_SERVER_URL="http://127.0.0.1:8099/"
  cd TAKIM_BAGLANTI_ARAYUZU
  python -B main.py

  # Onemli: onceki _images'i temizle ki resume karismasin:
  #   Remove-Item -Recurse -Force _images   (varsa)

Bitince tarayicida: http://127.0.0.1:8099/mock/score  (istatistik + sure)
Sonra .env'i gercek bilgilere geri dondur.
"""
import json, os, re, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_BASE = os.path.dirname(os.path.abspath(__file__))
SESSION = "THYZ_2026_Online_Yarisma"
TESTDIR = os.path.join(_BASE, "test")
DATA = os.path.join(TESTDIR, SESSION)
JSONL = os.path.join(DATA, "translations_log.jsonl")
REFS_JSON = os.path.join(DATA, "references.json")
PORT = 8099

# --- kare listesi ---
_frame_re = re.compile(r"^frame_(\d+)\.webp$")
_nums = sorted(int(_frame_re.match(f).group(1)) for f in os.listdir(DATA)
               if _frame_re.match(f))
TOTAL = len(_nums)


def fname(i):
    return f"frame_{_nums[i]:06d}.webp"


# --- health + GT (jsonl) ---
GT = {}
with open(JSONL, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        e = json.loads(line)
        GT[e["image"]] = (e.get("health", "1"), e.get("x"), e.get("y"), e.get("z"))


def _num(v):
    try:
        fv = float(v)
        return fv if fv == fv else None   # NaN -> None
    except (TypeError, ValueError):
        return None


# --- referanslar: url'leri localhost'a cevir, image path'leri KORU (pencere eslesmesi) ---
_refs_raw = json.load(open(REFS_JSON, encoding="utf-8"))
REFS = []
for i, r in enumerate(_refs_raw, 1):
    r = dict(r)
    r["url"] = f"http://127.0.0.1:{PORT}/api/reference/{i}/"
    r["session"] = f"http://127.0.0.1:{PORT}/api/session/1/"
    r["frame_start"] = f"http://127.0.0.1:{PORT}/api/frames/{r.get('order', i)}/"
    r["frame_end"] = f"http://127.0.0.1:{PORT}/api/frames/{r.get('order', i)}/"
    REFS.append(r)   # image_url / frame_start_image_url / frame_end_image_url DEGISMEDI

print(f"[replay] {TOTAL} kare, {len(REFS)} referans, oturum={SESSION}")

_lock = threading.Lock()
_state = {"index": 0, "subs": {}, "sub_times": {}, "rejected_406": 0, "ref_preds": {}}


def _score():
    subs = _state["subs"]
    times = sorted(_state["sub_times"].values())
    import statistics
    dt = [times[i + 1] - times[i] for i in range(len(times) - 1)]
    return {
        "session": SESSION, "total_frames": TOTAL, "submitted": len(subs),
        "current_index": _state["index"], "rejected_406": _state["rejected_406"],
        "ref_pred_frame_sayisi": len(_state["ref_preds"]),
        "kare_basi_ort_s": round(statistics.mean(dt), 3) if dt else None,
        "kare_basi_medyan_s": round(statistics.median(dt), 3) if dt else None,
        "NOT": "denied GT=NaN oldugu icin konum HATASI olculemez; bu bir sure/fonksiyon testidir.",
    }


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _bytes(self, data, ctype="image/webp"):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.rstrip("/") or "/"
        if path == "/progress":
            with _lock:
                i = _state["index"]
                self._json({"frame_index": i, "total_frames": TOTAL,
                            "completed": i >= TOTAL, "session_name": SESSION})
        elif path == "/frames":
            with _lock:
                i = _state["index"]
                if i >= TOTAL:
                    self._json([]); return
                self._json([{"url": f"http://127.0.0.1:{PORT}/api/frames/{i}/",
                             "image_url": f"/{SESSION}/{fname(i)}",
                             "video_name": SESSION}])
        elif path == "/translation":
            with _lock:
                i = _state["index"]
                if i >= TOTAL:
                    self._json([]); return
                h, x, y, z = GT.get(fname(i), ("1", None, None, None))
                self._json([{"image_url": f"/{SESSION}/{fname(i)}",
                             "translation_x": _num(x), "translation_y": _num(y),
                             "translation_z": _num(z), "health_status": h}])
        elif path == "/reference":
            self._json(REFS)
        elif path.startswith("/media/"):
            rel = path[len("/media/"):]                 # THYZ_.../frame_xxx.webp
            fp = os.path.join(TESTDIR, rel)
            if not os.path.isfile(fp):
                self._json({"detail": f"yok: {rel}"}, 404); return
            with open(fp, "rb") as f:
                self._bytes(f.read())
        elif path == "/mock/score":
            with _lock:
                self._json(_score())
        else:
            self._json({"detail": f"bilinmeyen GET {path}"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n) if n else b""
        path = self.path.rstrip("/") or "/"
        if path == "/auth":
            self._json({"token": "replay-token"})
        elif path == "/prediction":
            try:
                p = json.loads(raw)
            except ValueError:
                self._json({"detail": "gecersiz JSON"}, 400); return
            m = re.search(r"/api/frames/(\d+)/?$", str(p.get("frame", "")))
            if not m:
                self._json({"detail": "frame cozulemedi"}, 400); return
            idx = int(m.group(1))
            with _lock:
                if str(idx) in _state["subs"] or idx < _state["index"]:
                    _state["rejected_406"] += 1
                    self._json({"detail": "Already sent"}, 406); return
                if idx != _state["index"]:
                    self._json({"detail": "sirada degil"}, 406); return
                _state["subs"][str(idx)] = True
                _state["sub_times"][str(idx)] = time.time()
                if p.get("reference_predictions"):
                    _state["ref_preds"][str(idx)] = len(p["reference_predictions"])
                _state["index"] += 1
                if _state["index"] % 100 == 0:
                    print(f"[replay] {_state['index']}/{TOTAL}")
            self._json({"detail": "ok"}, 201)
        else:
            self._json({"detail": f"bilinmeyen POST {path}"}, 404)


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    print(f"[replay] http://127.0.0.1:{PORT}/ dinleniyor  (Ctrl+C ile durdur)")
    srv.serve_forever()
