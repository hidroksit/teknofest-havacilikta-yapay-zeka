"""Motion wiring: YALNIZ taşit track edilir, hareketli->'1' sabit->'0'.
Insan track edilmez (moving hep '-1'). best.pt yuklenmez; Tracker+VMT sinanir."""
import os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from task1 import config
from task1.schema import Detection
from task1.tracking import Tracker
from task1.frame_context import FrameContext

W, H = config.FRAME_W, config.FRAME_H
def _d(x1,y1,x2,y2,c,s=0.9): return Detection(x1,y1,x2,y2,c,config.CLASS_NAMES[c],score=s)

def static_bg():
    rng = np.random.default_rng(7)
    bg = (rng.random((H,W,3))*255).astype(np.uint8)
    for _ in range(60):
        col = tuple(int(v) for v in rng.integers(0,255,3))
        p1 = tuple(int(v) for v in rng.integers(0,min(W,H),2))
        p2 = tuple(int(v) for v in rng.integers(0,min(W,H),2))
        cv2.rectangle(bg,p1,p2,col,2)
    return bg

bg = static_bg(); tr = Tracker()
mv_hist, st_hist, human_hist = [], [], []
for n in range(1,9):
    frame = bg.copy()
    ctx = FrameContext(image_url=f"/s/f_{n:06d}.png", video_name="session", frame_bgr=frame, frame_no=n)
    mvx = 100 + (n-1)*25
    moving_car = _d(mvx,500,mvx+120,580,config.TASIT)
    static_car = _d(1400,300,1520,380,config.TASIT)
    walker     = _d(700,700,720,760,config.INSAN)          # insan: track EDILMEMELI
    tr.update([moving_car, static_car, walker], ctx)
    mv_hist.append(moving_car.moving_status)
    st_hist.append(static_car.moving_status)
    human_hist.append(walker.moving_status)

print("hareketli taşit:", mv_hist)
print("sabit taşit    :", st_hist)
print("insan          :", human_hist)
moving_ok = "1" in mv_hist[3:]
static_ok = all(s=="0" for s in st_hist)
human_ok  = all(s=="-1" for s in human_hist)     # insan asla hareket etiketi almaz
print("-"*50)
print("hareketli->'1':", moving_ok, "| sabit hep '0':", static_ok, "| insan hep '-1':", human_ok)
ok = moving_ok and static_ok and human_ok
print("Sonuc:", "GECTI" if ok else "BASARISIZ")
sys.exit(0 if ok else 1)
