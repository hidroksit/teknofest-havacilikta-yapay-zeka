"""Gorev 3 SURE testi — rastgele fotograflarda kare basi calisma suresi.

Ne olcer: DINOv3 model yukleme suresi + kare basi (detect_hybrid / refine_boxes /
SAM / toplam) sure. Boylece "1 kare ne kadarda bitiyor" ve SAM'in ekstra maliyeti
net gorulur. Tespit dogrulugu DEGIL, SURE olcer (referans rastgele bir kirpma).

NEDEN AYRI BETIK: torch/transformers yalniz senin venv'inde var (Cowork sandbox'inda yok).

Calistirma (venv aktifken, paket kokunde):
    python gorev3_sure_testi.py           # 15 rastgele foto
    python gorev3_sure_testi.py 30        # 30 foto
"""
import os, sys, time, glob, random
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
G3 = os.path.join(HERE, "gorevler", "gorev_3")
sys.path.insert(0, G3)

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

from run_detection import detect_hybrid, refine_boxes, suppress_overlaps
from src.backbone import DinoBackbone
from src.search import ReferenceMatcher
try:
    from src.sam import SamRefiner
except Exception:
    SamRefiner = None

IMG_DIR = os.path.join(HERE, "veri", "gorev_1_verisi", "images")
BACKBONE = os.path.join(G3, "dinov3_vits16_3")
SAM_WEIGHTS = os.path.join(G3, "mobile_sam.pt")
THRESH, COARSE = 0.55, 0.22           # Gorev3Detector ile ayni (guncel eşik 0.55)
WIN = [128, 224, 320]
N = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 15

TF = transforms.Compose([
    transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def embed_reference(img, model, device, n_rot=12):
    vs = [img.rotate(360.0 * k / n_rot, expand=True, fillcolor=(128, 128, 128))
          for k in range(n_rot)]
    vs.append(img.transpose(Image.FLIP_LEFT_RIGHT))
    out = []
    for v in vs:
        t = TF(v).unsqueeze(0).to(device)
        with torch.inference_mode():
            out.append(F.normalize(model(t), p=2, dim=1))
    return torch.cat(out, 0)


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {dev}")

    t0 = time.time()
    model = DinoBackbone(BACKBONE).to(dev)
    print(f"DINOv3 yukleme: {time.time() - t0:.1f} s")

    sam = None
    if SamRefiner is not None and os.path.exists(SAM_WEIGHTS):
        try:
            t0 = time.time()
            sam = SamRefiner(weights=SAM_WEIGHTS,
                             device="cuda" if torch.cuda.is_available() else "cpu")
            print(f"MobileSAM yukleme: {time.time() - t0:.1f} s")
        except Exception as e:
            print(f"MobileSAM yuklenemedi ({e}); yalniz refine_boxes olculecek.")

    imgs = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")))
    if not imgs:
        print(f"Foto bulunamadi: {IMG_DIR}"); return
    random.seed(1); random.shuffle(imgs)

    # Referans: rastgele bir fotografin merkezinden 320x320 kirpma (icerik onemsiz, sure icin)
    ref_full = Image.open(imgs[0]).convert("RGB")
    w, h = ref_full.size
    ref = ref_full.crop((w // 2 - 160, h // 2 - 160, w // 2 + 160, h // 2 + 160))
    matcher = ReferenceMatcher(dim=model.dim)
    matcher.add_reference(embed_reference(ref, model, dev), name="ref")
    matcher.build()

    targets = imgs[1:1 + N]
    print(f"\n{len(targets)} rastgele fotoda olculuyor (thresh={THRESH})...\n")
    print(f"{'#':>3} {'detect':>9} {'refine':>9} {'SAM':>9} {'TOPLAM':>9}")
    print("-" * 46)
    d_t, r_t, s_t, tot_t = [], [], [], []
    for i, ip in enumerate(targets):
        img = Image.open(ip).convert("RGB")
        t0 = time.time()
        dets, _ = detect_hybrid(img, matcher, model, dev, threshold=THRESH,
                                coarse_thresh=COARSE, win_sizes=WIN,
                                pad_percent=0.0, max_candidates=4)
        td = time.time() - t0
        t0 = time.time()
        dets_r = refine_boxes(img, list(dets), matcher, model, dev)
        tr = time.time() - t0
        ts = 0.0
        if sam is not None:
            t0 = time.time()
            _ = sam.refine(img, list(dets))
            ts = time.time() - t0
        suppress_overlaps(dets_r)
        total = td + tr + ts
        if i > 0:   # ilk kare isinma, ortalamaya katma
            d_t.append(td); r_t.append(tr); s_t.append(ts); tot_t.append(total)
        print(f"{i:>3} {td:>8.2f}s {tr:>8.2f}s {ts:>8.2f}s {total:>8.2f}s")

    if tot_t:
        print("-" * 46)
        print(f"ORT {np.mean(d_t):>7.2f}s {np.mean(r_t):>7.2f}s "
              f"{np.mean(s_t):>7.2f}s {np.mean(tot_t):>7.2f}s  (ilk kare haric)")
        print(f"\nKare basi ortalama: {np.mean(tot_t):.2f} s "
              f"(refine ile) | SAM ekstra: {np.mean(s_t):.2f} s")
        print("Not: Gorev 3 yalniz referans penceresinde (~10-40 kare) calisir,")
        print("     her karede degil. Hiz PUANLANMAZ ama oturuma yetismeli.")


if __name__ == "__main__":
    main()
