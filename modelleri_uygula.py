"""Modelleri test/THYZ_2026_Online_Yarisma fotograflarina UYGULA (sunucusuz, offline).

- Gorev 1 (nesne tespiti): her foto uzerinde kutu + sinif + inis/hareket durumu cizer.
- Gorev 3 (referans tespiti): references/ altindaki gercek referanslari, references.json'daki
  pencere karelerinde arar, bulunan kutuyu cizer.
Cikti goruntuleri  test/ciktilar_gorev1/  ve  test/ciktilar_gorev3/  altina kaydedilir.

torch/ultralytics/transformers senin venv'inde var; bu yuzden SEN calistiracaksin:
    python modelleri_uygula.py            # G1: ilk 60 foto, G3: her referanstan 4 kare
    python modelleri_uygula.py 150        # G1: ilk 150 foto
"""
import os, sys, glob, time, json, re
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "test", "THYZ_2026_Online_Yarisma")
OUT1 = os.path.join(HERE, "test", "ciktilar_gorev1")
OUT3 = os.path.join(HERE, "test", "ciktilar_gorev3")
os.makedirs(OUT1, exist_ok=True); os.makedirs(OUT3, exist_ok=True)

N1 = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 60
G3_PER_REF = 4                      # her referans penceresinden kac kare
COLORS = {"Tasit": (0, 200, 0), "Insan": (0, 165, 255),
          "UAP": (255, 0, 0), "UAI": (255, 0, 255)}


def imread(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def frames_sorted():
    fs = [f for f in os.listdir(DATA) if re.match(r"frame_\d+\.webp$", f)]
    return sorted(fs, key=lambda f: int(re.match(r"frame_(\d+)", f).group(1)))


# ===================== GOREV 1 =====================
def gorev1():
    sys.path.insert(0, os.path.join(HERE, "gorevler", "gorev_1"))
    from task1 import Task1Pipeline
    pipe = Task1Pipeline()
    print(f"[GOREV1] model yuklendi. Ilk {N1} foto isleniyor...")
    frames = frames_sorted()[:N1]
    tot, t0 = 0, time.time()
    for i, fn in enumerate(frames):
        img = imread(os.path.join(DATA, fn))
        if img is None:
            continue
        dets = pipe.process(frame_bgr=img, image_url=fn, video_name="UYGULA")
        for d in dets:
            c = COLORS.get(d.class_name, (255, 255, 255))
            x1, y1, x2, y2 = int(d.x1), int(d.y1), int(d.x2), int(d.y2)
            cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
            lbl = d.class_name
            if d.moving_status in ("0", "1"):
                lbl += " HRK" if d.moving_status == "1" else " SBT"
            if d.landing_status in ("0", "1"):
                lbl += " INE" if d.landing_status == "1" else " KPL"
            cv2.putText(img, lbl, (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)
        tot += len(dets)
        cv2.imwrite(os.path.join(OUT1, fn.replace(".webp", ".jpg")), img)
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(frames)}")
    dt = time.time() - t0
    print(f"[GOREV1] bitti: {len(frames)} foto, {tot} tespit, "
          f"{dt/max(len(frames),1)*1000:.0f} ms/foto -> {OUT1}\n")


# ===================== GOREV 3 =====================
def gorev3():
    G3 = os.path.join(HERE, "gorevler", "gorev_3")
    sys.path.insert(0, G3)
    import torch, torch.nn.functional as F
    from torchvision import transforms
    from PIL import Image
    from run_detection import detect_hybrid, refine_boxes, suppress_overlaps
    from src.backbone import DinoBackbone
    from src.search import ReferenceMatcher
    try:
        from src.sam import SamRefiner
    except Exception:
        SamRefiner = None

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[GOREV3] DINOv3 yukleniyor ({dev})...")
    model = DinoBackbone(os.path.join(G3, "dinov3_vits16_3")).to(dev)
    sam = None
    if SamRefiner is not None and os.path.exists(os.path.join(G3, "mobile_sam.pt")):
        try:
            sam = SamRefiner(weights=os.path.join(G3, "mobile_sam.pt"),
                             device="cuda" if torch.cuda.is_available() else "cpu")
            print("[GOREV3] MobileSAM aktif")
        except Exception as e:
            print(f"[GOREV3] SAM yok ({e}), refine_boxes kullanilacak")

    TF = transforms.Compose([
        transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    def embed(img, n=12):
        vs = [img.rotate(360.0*k/n, expand=True, fillcolor=(128, 128, 128)) for k in range(n)]
        vs.append(img.transpose(Image.FLIP_LEFT_RIGHT))
        out = []
        for v in vs:
            t = TF(v).unsqueeze(0).to(dev)
            with torch.inference_mode():
                out.append(F.normalize(model(t), p=2, dim=1))
        return torch.cat(out, 0)

    refs = json.load(open(os.path.join(DATA, "references.json"), encoding="utf-8"))
    fnum = lambda u: int(re.search(r"frame_(\d+)", u).group(1))
    for r in refs:
        order = r.get("order")
        ref_name = os.path.basename(r["image_url"])
        ref_path = os.path.join(DATA, "references", ref_name)
        if not os.path.exists(ref_path):
            print(f"  referans yok: {ref_name}"); continue
        a, b = fnum(r["frame_start_image_url"]), fnum(r["frame_end_image_url"])
        matcher = ReferenceMatcher(dim=model.dim)
        matcher.add_reference(embed(Image.open(ref_path).convert("RGB")), name=f"ref{order}")
        matcher.build()
        picks = np.linspace(a, b, G3_PER_REF, dtype=int)
        print(f"[GOREV3] referans {order} (kare {a}-{b}) araniyor...")
        for fi in picks:
            fp = os.path.join(DATA, f"frame_{fi:06d}.webp")
            if not os.path.exists(fp):
                continue
            timg = Image.open(fp).convert("RGB")
            t0 = time.time()
            dets, _ = detect_hybrid(timg, matcher, model, dev, threshold=0.55,
                                    coarse_thresh=0.22, win_sizes=[128, 224, 320],
                                    pad_percent=0.0, max_candidates=4)
            dets = sam.refine(timg, dets) if sam is not None else \
                refine_boxes(timg, dets, matcher, model, dev)
            dets = suppress_overlaps(dets)
            el = time.time() - t0
            img = imread(fp)
            tag = "eslesme YOK"
            if dets:
                d = dets[0]
                cv2.rectangle(img, (int(d["x1"]), int(d["y1"])),
                              (int(d["x2"]), int(d["y2"])), (0, 0, 255), 3)
                tag = f"ref{order} skor={d['score']:.2f}"
                cv2.putText(img, tag, (int(d["x1"]), max(0, int(d["y1"])-8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imwrite(os.path.join(OUT3, f"ref{order}_frame_{fi:06d}.jpg"), img)
            print(f"    kare {fi}: {tag}  ({el:.1f}s)")
    print(f"[GOREV3] bitti -> {OUT3}\n")


if __name__ == "__main__":
    gorev1()
    gorev3()
    print("TAMAM. Cikti goruntuleri:")
    print(f"  Gorev 1: {OUT1}")
    print(f"  Gorev 3: {OUT3}")
