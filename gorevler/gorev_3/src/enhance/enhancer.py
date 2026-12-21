"""
enhancer.py — Seviye 2 goruntu iyilestirme (klasik, OpenCV, ek agirlik yok).
============================================================================
detect_condition(img) : kareyi analiz edip bozulma tahmin eder
    -> "lowlight" | "haze" | "denoise" | "clahe"(varsayilan hafif)
enhance(img, mode)    : mode "auto"/"none"/"clahe"/"lowlight"/"dehaze"/"denoise"/"unsharp"
enhance_stats(img,m)  : (cikti, {mod, ms, keskinlik/kontrast/parlaklik onceki->sonraki})

Girdi/cikti: RGB uint8 numpy dizisi (HxWx3).
"""
import time
import numpy as np
import cv2


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def _entropy(g):
    hist = cv2.calcHist([g], [0], None, [256], [0, 256]).ravel()
    p = hist / max(hist.sum(), 1.0)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def metrics(img):
    g = _gray(img)
    return {
        "parlaklik": float(g.mean()),
        "kontrast": float(g.std()),
        "keskinlik": float(cv2.Laplacian(g, cv2.CV_64F).var()),
        "entropi": _entropy(g),
    }


# ---------- iyilestirme algoritmalari ----------
def clahe(img, clip=2.0, grid=8):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def gamma(img, g=0.55):
    lut = ((np.linspace(0, 1, 256) ** g) * 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def lowlight(img):
    return clahe(gamma(img, 0.55), clip=2.0)


def denoise(img):
    m = cv2.medianBlur(img, 3)              # olu piksel / tuz-biber icin
    return cv2.bilateralFilter(m, 5, 45, 45)  # kenar-koruyan hizli gurultu azaltma


def unsharp(img, amount=1.0):
    blur = cv2.GaussianBlur(img, (0, 0), 2.0)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


def _dark_channel(imgf, size=15):
    mn = imgf.min(axis=2)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    return cv2.erode(mn, k)


def dehaze(img, omega=0.9, t0=0.1, size=15):
    f = img.astype(np.float32) / 255.0
    dc = _dark_channel(f, size)
    flat = dc.ravel()
    n = max(1, int(len(flat) * 0.001))
    idx = np.argsort(flat)[-n:]
    A = f.reshape(-1, 3)[idx].max(axis=0)
    t = 1.0 - omega * _dark_channel(f / np.maximum(A, 1e-6), size)
    t = np.clip(t, t0, 1.0)[..., None]
    J = (f - A) / t + A
    return (np.clip(J, 0, 1) * 255).astype(np.uint8)


# ---------- otomatik tespit + secim ----------
def detect_condition(img):
    g = _gray(img)
    bright = float(g.mean()); contrast = float(g.std())
    dc = float(_dark_channel(img.astype(np.float32) / 255.0, 15).mean())
    med = cv2.medianBlur(g, 3)
    noise = float(np.mean(np.abs(g.astype(np.int16) - med.astype(np.int16))))
    if bright < 60:
        return "lowlight"
    if dc > 0.55 and contrast < 45:
        return "haze"
    if noise > 6:
        return "denoise"
    return "clahe"


def enhance(img, mode="auto"):
    if mode == "none":
        return img
    if mode == "auto":
        mode = detect_condition(img)
    if mode == "clahe":
        return clahe(img)
    if mode == "lowlight":
        return lowlight(img)
    if mode in ("dehaze", "haze"):
        return dehaze(img)
    if mode == "denoise":
        return denoise(img)
    if mode == "unsharp":
        return unsharp(img)
    return img


def enhance_stats(img, mode="auto"):
    chosen = detect_condition(img) if mode == "auto" else mode
    t0 = time.time()
    out = enhance(img, mode)
    ms = (time.time() - t0) * 1000.0
    b = metrics(img); a = metrics(out)
    return out, {
        "mod": chosen, "ms": round(ms, 1),
        "keskinlik": (round(b["keskinlik"], 1), round(a["keskinlik"], 1)),
        "kontrast": (round(b["kontrast"], 1), round(a["kontrast"], 1)),
        "parlaklik": (round(b["parlaklik"], 1), round(a["parlaklik"], 1)),
    }
