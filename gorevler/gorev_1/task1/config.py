"""Gorev 1 (nesne tespiti) tek nokta ayar dosyasi.

Sinif idleri arayuz sozlesmesiyle ayni 0-indeksli: Tasit(0) Insan(1) UAP(2) UAI(3).
Birlestiren kisi bu id'leri arayuzun DetectedObject'ine verirken +1 kaydirir
(sunucu int(cls[0])+1 yapar). Bu paket 0-indeksli calisir; kaydirma entegrasyonda.
"""

# --- Sinif haritasi ---
TASIT, INSAN, UAP, UAI = 0, 1, 2, 3
CLASS_NAMES = {TASIT: "Tasit", INSAN: "Insan", UAP: "UAP", UAI: "UAI"}

# --- Dedektor ---
import os as _os


def _resolve_weights():
    """Agirlik dosyasini paket konumuna GORE cozer (CWD'den bagimsiz).
    Once paketteki gorev_1_yolo.pt, sonra weights/best.pt denenir."""
    _here = _os.path.dirname(_os.path.abspath(__file__))      # .../gorev_1/task1
    _root = _os.path.dirname(_here)                            # .../gorev_1
    for cand in (_os.path.join(_root, "gorev_1_yolo.pt"),
                 _os.path.join(_root, "weights", "best.pt"),
                 _os.path.join(_root, "best.pt")):
        if _os.path.exists(cand):
            return cand
    return _os.path.join(_root, "gorev_1_yolo.pt")            # varsayilan


def _auto_device():
    """GPU gercekten calisiyorsa 0, degilse 'cpu'. Blackwell/torch uyumsuzlugunda
    veya GPU yoksa sessizce CPU'ya duser -> cokme yerine calisir. (Hiz puanlanmaz.)"""
    try:
        import torch
        if torch.cuda.is_available():
            _t = torch.tensor([1.0], device="cuda")
            _ = _t * 2
            return 0
    except Exception:
        pass
    return "cpu"


WEIGHTS_PATH = _resolve_weights()
DEVICE = _auto_device()           # otomatik: GPU calisiyorsa 0, yoksa "cpu"
CONF_THRES = 0.50
IOU_THRES = 0.6                   # bizim class-agnostic NMS IoU esigi (collapse ONCESI)
MODEL_NMS_IOU = 0.7               # YOLO'nun kendi ic NMS'i (gevsek; asil NMS bizde)
INFER_IMGSZ = 1280                # cikarim cozunurlugu (640 kucuk-insani yok eder; native'e yakin)

# best.pt sinif id -> team_cls. OLCULDU: best.pt names={0:tasit,1:insan,2:uap,3:uai}
# yani identity. Model farkli sirada egitilirse SADECE burayi degistir.
MODEL_CLS_MAP = {0: TASIT, 1: INSAN, 2: UAP, 3: UAI}

# --- SAHI (opsiyonel tiling; kucuk-insan kuyrugu icin) ---
USE_SAHI = False                 # KAPALI (olcum: SAHI ~2.3s/kare -> 90dk'da 2250 kare
                                 # bitmez; ayrica asiri-tespit precision'i dusuruyordu).
                                 # Tekrar acmak: True yap + `pip install sahi`.
                                 # A/B icin: sahi_ab_test.py
SAHI_TILE = 640
SAHI_OVERLAP = 0.2

# --- Kare boyutu (RGB 1080p yarisma) ---
FRAME_W = 1920
FRAME_H = 1080

# --- Hareket (motion) ---
ENABLE_TRACKING = True
# YALNIZ TASIT track edilir ve moving_status alir. Insan/UAP/UAI asla hareket etiketi almaz.
# Insan kutulari SADECE ego-motion homografi maskesinde kullanilir (asagi bak).
MOTION_MASK_CLASSES = (TASIT, INSAN)   # homografi ozellik cikariminda maskelenen siniflar
MOTION_FPS = 7.5
MOTION_TRACK_ACT_THRES = 0.25
MOTION_LOST_BUFFER = 30
MOTION_MIN_MATCH_THRES = 0.80
MOTION_HOMO_MAX_DIM = 960
MOTION_HOMO_MAX_FEAT = 3000
MOTION_WINDOW = 7
MOTION_MIN_SAMPLES = 4
# UYARI: asagidaki 3 esik PROVISIONAL. Etiketli hareketli araliklarla kalibre et;
# final degerlendirme kareleri UZERINDE ayarlama.
MOTION_MOVE_ON = 0.08
MOTION_MOVE_OFF = 0.05
MOTION_FAST_MOVE = 0.12

# --- Inis (landing) geometrik kural katmani ---
# Resmi kural: Inilebilir("1") <=> alanin TAMAMI karede VE uzerinde cisim yok.
LANDING_BORDER_MARGIN_PX = 2
LANDING_OBSTACLE_CLASSES = (TASIT, INSAN)
LANDING_OCC_OBJ_FRAC = 0.5
LANDING_OCC_REGION_FRAC = 0.10
LANDING_PROXIMITY_MARGIN_PX = 0
LANDING_OCC_ANY_OVERLAP = True     # GT saf-cakisma ile etiketli OLCULDU (%80.7)
LANDING_MIN_OVERLAP_PX2 = 0        # gurultu guardi; best.pt kutulariyla >0 kalibre edilebilir
