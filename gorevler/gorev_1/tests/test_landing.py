"""Inis geometrik kurali birim testi (ag/model/goruntu gerekmez)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from task1 import config
from task1.schema import Detection
from task1.logic import finalize_statuses

W, H = config.FRAME_W, config.FRAME_H
def _d(x1,y1,x2,y2,c): return Detection(x1,y1,x2,y2,c,config.CLASS_NAMES[c])
def uap(*b): return _d(*b, config.UAP)
def uai(*b): return _d(*b, config.UAI)
def car(*b): return _d(*b, config.TASIT)
def man(*b): return _d(*b, config.INSAN)

def landing_of(det, scene):
    finalize_statuses(scene)
    return det.landing_status

cases = []
r = uap(800,400,1000,600);              cases.append(("bos, tam icerde UAP", landing_of(r,[r]), "1"))
r = uap(0,400,200,600);                 cases.append(("sol kenara degen UAP", landing_of(r,[r]), "0"))
r = uap(800,400,1000,600); c=car(880,460,980,560); cases.append(("uzerinde arac", landing_of(r,[r,c]), "0"))
r = uai(800,400,1000,600); p=man(1010,500,1050,560); cases.append(("yaninda insan (prox=0)", landing_of(r,[r,p]), "1"))
config.LANDING_PROXIMITY_MARGIN_PX = 40
r = uai(800,400,1000,600); p=man(1010,500,1050,560); cases.append(("yaninda insan (prox=40)", landing_of(r,[r,p]), "0"))
config.LANDING_PROXIMITY_MARGIN_PX = 0
r = uap(800,400,1000,600); c=car(995,595,1015,615); cases.append(("kucuk kose temasi", landing_of(r,[r,c]), "0"))
r = uap(800,400,1000,600); c=car(1100,700,1200,800); cases.append(("cisim ayrik", landing_of(r,[r,c]), "1"))
r = uai(800,H-100,1000,H);              cases.append(("alt kenara degen UAI", landing_of(r,[r]), "0"))

fails = sum(got != exp for _, got, exp in cases)
print(f"{'durum':<34}{'bek':>5}{'sonuc':>7}")
print("-"*50)
for name, got, exp in cases:
    print(f"{name:<34}{exp:>5}{got:>7}  {'OK' if got==exp else 'FAIL'}")
print("-"*50); print("FAILS:", fails)
sys.exit(1 if fails else 0)
