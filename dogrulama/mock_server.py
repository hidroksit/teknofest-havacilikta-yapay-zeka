"""Yarışma değerlendirme sunucusu MOCK'u — genel prova için.

Resmi TAKIM_BAGLANTI_ARAYUZU'nun beklediği endpoint'leri birebir taklit eder:
  POST /auth/         -> {"token": ...}
  GET  /progress/     -> {frame_index, total_frames, completed, session_name}
  GET  /frames/       -> [tek kare]  (tahmin gelmeden aynı kare döner)
  GET  /translation/  -> [mevcut karenin çevirisi]  (health string '0'/'1')
  GET  /media/frames/<ad>.webp -> kare görüntüsü (PNG'den webp'e çevrilir, önbellekli)
  POST /prediction/   -> 201; aynı kareye ikinci tahmin -> 406 (yarışma kuralı)
  GET  /reference/    -> []  (Görev 3 provada yok)

Yönetim (resmi arayüz kullanmaz, sadece prova sürücüsü):
  GET  /mock/score    -> denied E ve istatistikler
  POST /mock/reset    -> oturumu başa sar, tahminleri sil

Veri: 2026 RGB örnek seti; kare seçimi OfflineSource ile birebir (num %% 4 == 0,
GT'de karşılığı olan). Health: ilk 450 kare '1', sonrası '0' (GT alanları null).
"""
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd
import cv2

# Yollar bu dosyanın konumuna GÖRE çözülür: <paket>/dogrulama/veri/ altına
# 2026 RGB örnek seti kopyalanmalı (KURULUM_NOTU.md "Doğrulama koşumu" bölümü).
_BASE = os.path.dirname(os.path.abspath(__file__))
FRAMES_DIR = os.path.join(_BASE, "veri", "frames_rgb_30fps")
GT_CSV = os.path.join(_BASE, "veri", "THYZ_2026_Ornek_Veri_1_translation.csv")
WEBP_CACHE = os.path.join(_BASE, "_webp_cache")
SUBMISSIONS_FILE = os.path.join(_BASE, "mock_submissions.json")

SESSION_NAME = "PROVA_2026_RGB"
HEALTHY_FRAMES = 450
STEP = 4          # 30fps -> 7.5fps
PORT = 8099
WEBP_QUALITY = 90

os.makedirs(WEBP_CACHE, exist_ok=True)

# --- kare listesi: OfflineSource ile birebir aynı seçim ---------------------
_gt = pd.read_csv(GT_CSV)
_gt["_key"] = _gt["frame_numbers"].str.strip()
_gt_index = _gt.set_index("_key")

_num_re = re.compile(r"(\d+)")
_frames = []   # (png_adı, webp_adı, gt_xyz)
for fname in sorted(f for f in os.listdir(FRAMES_DIR)
                    if f.lower().endswith((".jpg", ".png", ".jpeg", ".webp"))):
    m = _num_re.search(fname)
    if not m or int(m.group(1)) % STEP != 0:
        continue
    stem = os.path.splitext(fname)[0]
    if stem not in _gt_index.index:
        continue
    row = _gt_index.loc[stem]
    xyz = (float(row["translation_x"]), float(row["translation_y"]),
           float(row["translation_z"]))
    _frames.append((fname, stem + ".webp", xyz))

TOTAL = len(_frames)
print(f"[mock] {TOTAL} kare hazır ({SESSION_NAME}); ilk {HEALTHY_FRAMES} health=1")

# --- Görev 3 referansı: kare 35'in merkezinden kırpma; pencere kare 30-40 ---
REF_WINDOW = (30, 40)
_ref_png: bytes | None = None


def _build_reference() -> bytes:
    global _ref_png
    if _ref_png is None:
        raw = np.fromfile(os.path.join(FRAMES_DIR, _frames[35][0]), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        crop = img[h//2 - 200:h//2 + 200, w//2 - 200:w//2 + 200]
        ok, buf = cv2.imencode(".png", crop)
        _ref_png = buf.tobytes()
    return _ref_png

# --- durum -------------------------------------------------------------------
_lock = threading.Lock()
_state = {"index": 0, "submissions": {}, "sub_times": {}, "rejected_406": 0}


def _save_submissions():
    with open(SUBMISSIONS_FILE, "w", encoding="utf-8") as f:
        json.dump({"submissions": _state["submissions"],
                   "sub_times": _state["sub_times"]}, f)


def _webp_bytes(idx: int) -> bytes:
    png_name, webp_name, _ = _frames[idx]
    cache_path = os.path.join(WEBP_CACHE, webp_name)
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return f.read()
    # cv2.imread Windows'ta Türkçe karakterli yolda çalışmaz -> fromfile+imdecode
    raw = np.fromfile(os.path.join(FRAMES_DIR, png_name), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"görüntü okunamadı: {png_name}")
    ok, buf = cv2.imencode(".webp", img, [cv2.IMWRITE_WEBP_QUALITY, WEBP_QUALITY])
    if not ok:
        raise RuntimeError(f"webp encode başarısız: {png_name}")
    data = buf.tobytes()
    with open(cache_path, "wb") as f:
        f.write(data)
    return data


def _score() -> dict:
    subs = _state["submissions"]
    denied_err, denied_missing = [], 0
    healthy_err = []
    for i in range(TOTAL):
        _, _, gt = _frames[i]
        denied = i >= HEALTHY_FRAMES
        s = subs.get(str(i))
        if s is None:
            if denied:
                denied_missing += 1
            continue
        e = float(np.sqrt((s[0]-gt[0])**2 + (s[1]-gt[1])**2 + (s[2]-gt[2])**2))
        (denied_err if denied else healthy_err).append(e)
    times = sorted(_state["sub_times"].values())
    dt = np.diff(times) if len(times) > 1 else []
    return {
        "session": SESSION_NAME,
        "total_frames": TOTAL,
        "submitted": len(subs),
        "current_index": _state["index"],
        "rejected_406": _state["rejected_406"],
        "healthy_n": len(healthy_err),
        "healthy_E": float(np.mean(healthy_err)) if healthy_err else None,
        "denied_n": len(denied_err),
        "denied_missing": denied_missing,
        "denied_E": float(np.mean(denied_err)) if denied_err else None,
        "mean_frame_interval_s": float(np.mean(dt)) if len(dt) else None,
        "median_frame_interval_s": float(np.median(dt)) if len(dt) else None,
        "ref_pred_frames": sorted(int(k) for k in _state.get("ref_preds", {})),
        "ref_preds": _state.get("ref_preds", {}),
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):   # konsolu sessiz tut
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.rstrip("/") or "/"
        if path == "/progress":
            with _lock:
                i = _state["index"]
                self._json({"frame_index": i, "total_frames": TOTAL,
                            "completed": i >= TOTAL, "session_name": SESSION_NAME})
        elif path == "/frames":
            with _lock:
                i = _state["index"]
                if i >= TOTAL:
                    self._json([])
                    return
                _, webp_name, _ = _frames[i]
                self._json([{
                    "url": f"http://127.0.0.1:{PORT}/api/frames/{i}/",
                    "image_url": f"/frames/{webp_name}",
                    "video_name": SESSION_NAME,
                }])
        elif path == "/translation":
            with _lock:
                i = _state["index"]
                if i >= TOTAL:
                    self._json([])
                    return
                _, webp_name, xyz = _frames[i]
                if i < HEALTHY_FRAMES:
                    self._json([{
                        "image_url": f"/frames/{webp_name}",
                        "translation_x": xyz[0], "translation_y": xyz[1],
                        "translation_z": xyz[2], "health_status": "1",
                    }])
                else:
                    self._json([{
                        "image_url": f"/frames/{webp_name}",
                        "translation_x": None, "translation_y": None,
                        "translation_z": None, "health_status": "0",
                    }])
        elif path.startswith("/media/frames/"):
            name = path.split("/")[-1]
            idx = next((k for k, (_, w, _) in enumerate(_frames) if w == name), None)
            if idx is None:
                self._json({"detail": "not found"}, 404)
                return
            data = _webp_bytes(idx)
            self.send_response(200)
            self.send_header("Content-Type", "image/webp")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == "/reference":
            a, b = REF_WINDOW
            self._json([{
                "url": f"http://127.0.0.1:{PORT}/api/reference/1/",
                "session": SESSION_NAME,
                "image_url": "/references/ref_1.png",
                "frame_start": a, "frame_end": b,
                "frame_start_image_url": f"/frames/{_frames[a][1]}",
                "frame_end_image_url": f"/frames/{_frames[b][1]}",
                "order": 1,
            }])
        elif path == "/media/references/ref_1.png":
            data = _build_reference()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == "/mock/score":
            with _lock:
                self._json(_score())
        else:
            self._json({"detail": f"bilinmeyen GET {path}"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b""
        path = self.path.rstrip("/") or "/"
        if path == "/auth":
            self._json({"token": "mock-token-prova"})
        elif path == "/prediction":
            try:
                payload = json.loads(raw)
            except ValueError:
                self._json({"detail": "geçersiz JSON"}, 400)
                return
            m = re.search(r"/api/frames/(\d+)/?$", str(payload.get("frame", "")))
            if not m:
                self._json({"detail": "frame alanı çözülemedi"}, 400)
                return
            idx = int(m.group(1))
            with _lock:
                if str(idx) in _state["submissions"] or idx < _state["index"]:
                    # Yarışma kuralı: kare başına tek tahmin
                    _state["rejected_406"] += 1
                    self._json({"detail": "Already sent"}, 406)
                    return
                if idx != _state["index"]:
                    self._json({"detail": "sıradaki kare değil"}, 406)
                    return
                trs = payload.get("detected_translations") or []
                if trs:
                    t = trs[0]
                    _state["submissions"][str(idx)] = [
                        float(t["translation_x"]), float(t["translation_y"]),
                        float(t["translation_z"])]
                rps = payload.get("reference_predictions") or []
                if rps:
                    _state.setdefault("ref_preds", {})[str(idx)] = rps
                # tahminsiz (boş detected_translations) gönderim de kareyi ilerletir
                _state["sub_times"][str(idx)] = time.time()
                _state["index"] += 1
                _save_submissions()
            self._json({"detail": "ok"}, 201)
        elif path == "/mock/reset":
            with _lock:
                _state["index"] = 0
                _state["submissions"] = {}
                _state["sub_times"] = {}
                _state["rejected_406"] = 0
                _state["ref_preds"] = {}
                if os.path.exists(SUBMISSIONS_FILE):
                    os.remove(SUBMISSIONS_FILE)
            print("[mock] RESET")
            self._json({"detail": "reset ok"})
        else:
            self._json({"detail": f"bilinmeyen POST {path}"}, 404)


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"[mock] http://127.0.0.1:{PORT}/ dinleniyor")
    srv.serve_forever()
