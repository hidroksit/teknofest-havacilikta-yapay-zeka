"""Gercek best.pt ile uctan uca smoke testi.
Task1Pipeline'i kurar, 3 ardisik kare isler, her karede gecerli Detection ciktisi
ve hatasiz motion ilerleyisini dogrular. GPU yoksa DEVICE'i cpu'ya cevir."""
import os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from task1 import config
config.DEVICE = "cpu"                      # bu makinede GPU yoksa
from task1 import Task1Pipeline

W, H = config.FRAME_W, config.FRAME_H
VALID_L = {"-1","0","1"}; VALID_M = {"-1","0","1"}

def textured(shift):
    rng = np.random.default_rng(0)
    base = (rng.random((H+40,W+40,3))*255).astype(np.uint8)
    for _ in range(40):
        col = tuple(int(v) for v in rng.integers(0,255,3))
        p1 = tuple(int(v) for v in rng.integers(0,min(W,H),2))
        p2 = tuple(int(v) for v in rng.integers(0,min(W,H),2))
        cv2.rectangle(base,p1,p2,col,2)
    return base[shift:shift+H, shift:shift+W].copy()

def validate(dets):
    errs = []
    for d in dets:
        if d.landing_status not in VALID_L: errs.append(f"bad landing {d.landing_status}")
        if d.moving_status not in VALID_M:  errs.append(f"bad moving {d.moving_status}")
        if d.class_name=="Tasit" and d.moving_status not in ("0","1"): errs.append("Tasit moving 0/1")
        if d.class_name=="Tasit" and d.landing_status!="-1": errs.append("Tasit landing -1")
        if d.class_name in ("UAP","UAI") and d.landing_status not in ("0","1"): errs.append("UAP/UAI landing 0/1")
        if d.class_name in ("UAP","UAI") and d.moving_status!="-1": errs.append("UAP/UAI moving -1")
        if d.class_name=="Insan" and (d.landing_status!="-1" or d.moving_status!="-1"): errs.append("Insan -1/-1")
    return errs

pipe = Task1Pipeline()
print("best.pt names:", pipe.detector.model.names)
total = 0
for n in range(1,4):
    dets = pipe.process(frame_bgr=textured(n*5), image_url=f"/s/f_{n:06d}.png", video_name="session")
    errs = validate(dets); total += len(errs)
    print(f"frame {n}: {'OK ' if not errs else 'ERR'} dets={len(dets)}")
    for e in errs: print("  -", e)
print("-"*40); print("TOPLAM HATA:", total)
print("Sonuc:", "GECTI (wiring saglam)" if total==0 else "BASARISIZ")
sys.exit(0 if total==0 else 1)
