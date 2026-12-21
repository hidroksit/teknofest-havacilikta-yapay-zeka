"""Gorev 1 degerlendirme — mAP@0.5, sinif basi Precision/Recall/F1, kare basi sure.

veri/gorev_1_verisi (YOLO formati: images/*.jpg + labels/*.txt) uzerinde
Task1Pipeline'i kosturur, tespitleri ground-truth ile kiyaslar.

NEDEN AYRI BETIK: torch/ultralytics yalniz senin venv'inde var; bu yuzden bu
betigi SEN calistirmalisin (Cowork sandbox'inda torch yok).

Calistirma (venv aktifken, paket kokunde):
    venv\\Scripts\\activate
    python gorev1_degerlendirme.py            # varsayilan 200 resim
    python gorev1_degerlendirme.py 500        # 500 resim
    python gorev1_degerlendirme.py 500 nosahi # SAHI'yi bu kosum icin kapat (hizli)

Notlar:
  - mAP@0.5 esik-bagimsiz; P/R/F1 conf esigi (config.CONF_THRES) uzerinde.
  - Etikette sadece sinif+kutu var -> yalniz TESPIT metrikleri (inis/hareket degil).
  - class_agnostic_nms'i acip/kapatip (pipeline.py) bu betikle kiyaslayabilirsin.
"""
import os, sys, time, glob, random
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
G1 = os.path.join(HERE, "gorevler", "gorev_1")
sys.path.insert(0, G1)

from task1 import config

# --- argumanlar ---
N = 200
if len(sys.argv) > 1 and sys.argv[1].isdigit():
    N = int(sys.argv[1])
if "nosahi" in sys.argv:
    config.USE_SAHI = False        # Task1Pipeline kurulmadan ONCE degistir

from task1.pipeline import Task1Pipeline

DATA = os.path.join(HERE, "veri", "gorev_1_verisi")
IMG_DIR = os.path.join(DATA, "images")
LBL_DIR = os.path.join(DATA, "labels")
IOU_THR = 0.5
NAMES = {0: "Tasit", 1: "Insan", 2: "UAP", 3: "UAI"}


def load_gt(lbl_path, W, H):
    boxes, labels = [], []
    if not os.path.exists(lbl_path):
        return boxes, labels
    for line in open(lbl_path, encoding="utf-8"):
        p = line.split()
        if len(p) < 5:
            continue
        c = int(float(p[0])); cx, cy, w, h = map(float, p[1:5])
        boxes.append([(cx - w / 2) * W, (cy - h / 2) * H,
                      (cx + w / 2) * W, (cy + h / 2) * H])
        labels.append(c)
    return boxes, labels


def iou_1toM(box, boxes):
    if len(boxes) == 0:
        return np.zeros(0)
    b = np.array(boxes, float); a = np.array(box, float)
    x1 = np.maximum(a[0], b[:, 0]); y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[2], b[:, 2]); y2 = np.minimum(a[3], b[:, 3])
    iw = np.clip(x2 - x1, 0, None); ih = np.clip(y2 - y1, 0, None); inter = iw * ih
    aa = (a[2] - a[0]) * (a[3] - a[1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa + ab - inter, 1e-9)


def ap_101(rec, prec):
    ap = 0.0
    for t in np.linspace(0, 1, 101):
        ap += (prec[rec >= t].max() if np.any(rec >= t) else 0.0) / 101.0
    return ap


def main():
    imgs = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")))
    if not imgs:
        print(f"Resim bulunamadi: {IMG_DIR}"); return
    random.seed(0); random.shuffle(imgs); imgs = imgs[:N]

    pipe = Task1Pipeline()
    sahi_ok = getattr(pipe.detector, "_sahi_model", None) is not None

    preds = {c: [] for c in NAMES}      # cls -> (score, img_idx, box)
    gt_store, n_gt, times = [], {c: 0 for c in NAMES}, []

    for i, ip in enumerate(imgs):
        img = cv2.imdecode(np.fromfile(ip, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            gt_store.append({c: [] for c in NAMES}); continue
        H, W = img.shape[:2]
        t0 = time.perf_counter()
        dets = pipe.process(frame_bgr=img, image_url=os.path.basename(ip),
                            video_name="EVAL")
        if i > 0:
            times.append(time.perf_counter() - t0)   # ilk kare isinma, atla
        gb, gl = load_gt(os.path.join(LBL_DIR,
                         os.path.splitext(os.path.basename(ip))[0] + ".txt"), W, H)
        gd = {c: [] for c in NAMES}
        for b, l in zip(gb, gl):
            if l in gd:
                gd[l].append(b); n_gt[l] += 1
        gt_store.append(gd)
        for d in dets:
            preds.setdefault(d.team_cls, []).append(
                (float(d.score), i, [d.x1, d.y1, d.x2, d.y2]))
        if (i + 1) % 25 == 0:
            print(f"  ...{i + 1}/{len(imgs)} kare islendi")

    print(f"\n{len(imgs)} resim | SAHI aktif: {sahi_ok} | cihaz: {config.DEVICE} "
          f"| IoU esik {IOU_THR}\n")
    print(f"{'sinif':7} {'GT':>6} {'Pred':>6} {'P':>7} {'R':>7} {'F1':>7} {'AP50':>7}")
    print("-" * 50)
    aps, f1s = [], []
    for c in NAMES:
        entries = sorted(preds.get(c, []), key=lambda e: -e[0])
        matched = [np.zeros(len(gt_store[i][c]), bool) for i in range(len(imgs))]
        tp = np.zeros(len(entries)); fp = np.zeros(len(entries))
        for k, (s, i, box) in enumerate(entries):
            gbx = gt_store[i][c]
            if len(gbx) == 0:
                fp[k] = 1; continue
            ious = iou_1toM(box, gbx); j = int(np.argmax(ious))
            if ious[j] >= IOU_THR and not matched[i][j]:
                tp[k] = 1; matched[i][j] = True
            else:
                fp[k] = 1
        npos = n_gt[c]
        tpc, fpc = np.cumsum(tp), np.cumsum(fp)
        rec = tpc / max(npos, 1); prec = tpc / np.maximum(tpc + fpc, 1e-9)
        ap = ap_101(rec, prec) if (npos > 0 and len(entries) > 0) else 0.0
        TP, FP = tp.sum(), fp.sum(); FN = npos - TP
        P = TP / max(TP + FP, 1e-9); R = TP / max(npos, 1e-9)
        F1 = 2 * P * R / max(P + R, 1e-9)
        print(f"{NAMES[c]:7} {npos:6d} {len(entries):6d} {P:7.3f} {R:7.3f} "
              f"{F1:7.3f} {ap:7.3f}")
        if npos > 0:
            aps.append(ap); f1s.append(F1)
    print("-" * 50)
    print(f"mAP@0.5 = {np.mean(aps):.4f}    ortalama F1 = {np.mean(f1s):.4f}")
    if times:
        t = np.array(times)
        print(f"Kare basi sure: ort {t.mean() * 1000:.0f} ms  medyan "
              f"{np.median(t) * 1000:.0f} ms  ->  {1 / t.mean():.2f} FPS")
        print(f"(Yarisma butcesi 7.5 fps = 133 ms/kare; hiz PUANLANMAZ ama akisa yetismeli.)")


if __name__ == "__main__":
    main()
