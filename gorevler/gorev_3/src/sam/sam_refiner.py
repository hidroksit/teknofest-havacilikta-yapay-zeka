"""
sam_refiner.py — Matcher adimi: DINO'nun buldugu kutuyu SAM ile piksel-hassas kutuya cevirir.
ultralytics (MobileSAM) kullanir; agirlik ilk calismada iner (mobile_sam.pt).
"""
from __future__ import annotations
import numpy as np
import cv2
try:
    import torch
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False


class SamRefiner:
    def __init__(self, weights="mobile_sam.pt", device=None):
        from ultralytics import SAM
        self.model = SAM(weights)
        self.device = device or ("cuda" if (_HAS_TORCH and torch.cuda.is_available()) else "cpu")

    def refine(self, image, detections, pad=0.10):
        if not detections:
            return detections
        img = np.array(image)
        H, W = img.shape[:2]
        out = []
        for det in detections:
            x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
            bw, bh = x2 - x1, y2 - y1
            px, py = int(bw * pad), int(bh * pad)
            bx1, by1 = max(0, x1 - px), max(0, y1 - py)
            bx2, by2 = min(W, x2 + px), min(H, y2 + py)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            try:
                res = self.model.predict(img, bboxes=[[bx1, by1, bx2, by2]],
                                         points=[[cx, cy]], labels=[1],
                                         verbose=False, device=self.device)
            except Exception:
                out.append(det); continue
            r = res[0]
            if getattr(r, "masks", None) is None or r.masks is None or len(r.masks.data) == 0:
                out.append(det); continue
            m = r.masks.data[0].detach().cpu().numpy()
            if m.shape[0] != H or m.shape[1] != W:
                m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            ys, xs = np.where(m > 0.5)
            if len(xs) == 0:
                out.append(det); continue
            # SAM yalnizca DINO kutusu ICINDE kalsin (asla buyutme)
            nx1 = max(x1, int(xs.min())); ny1 = max(y1, int(ys.min()))
            nx2 = min(x2, int(xs.max())); ny2 = min(y2, int(ys.max()))
            if nx2 - nx1 < 3 or ny2 - ny1 < 3:
                out.append(det); continue
            # maske prompt kutusunun neredeyse tamamini kapliyorsa -> arka plan segmenti, SAM'i reddet
            prompt_area = max(1.0, float((bx2 - bx1) * (by2 - by1)))
            if float((m > 0.5).sum()) / prompt_area > 0.85:
                out.append(det); continue
            nd = dict(det)
            nd["x1"], nd["y1"], nd["x2"], nd["y2"] = nx1, ny1, nx2, ny2
            out.append(nd)
        return out
