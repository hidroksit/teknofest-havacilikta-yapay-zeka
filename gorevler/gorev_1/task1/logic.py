"""Gorev 1 mantik katmani: iniş (landing) + hareket (motion) durumu sonlandirma.

Iniş kurali (teknik sartname): Inilebilir("1") olmasi icin UAP/UAI alaninin
  (1) TAMAMI kare icinde olmali, VE
  (2) uzerinde HERHANGI BIR cisim (tasit/insan) bulunmamali.
Aksi halde Inilemez("0").

Hareket: taşitlarin moving_status'unu Tracker zaten yazdi ("1"/"0"). Burada YALNIZ
sinif basi gecerli araligi sabitleriz ve tracker'in yazdigini EZMEYIZ (yalnizca hic
yazilmamis taşiti varsayilan "0"=Sabit yapariz).
"""
from . import config


def _area(d):
    return max(0.0, d.x2 - d.x1) * max(0.0, d.y2 - d.y1)

def _inter(ax1, ay1, ax2, ay2, b):
    ix1 = max(ax1, b.x1); iy1 = max(ay1, b.y1)
    ix2 = min(ax2, b.x2); iy2 = min(ay2, b.y2)
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

def _fully_in_frame(r, W, H, m):
    return (r.x1 > m) and (r.y1 > m) and (r.x2 < W - m) and (r.y2 < H - m)


def _is_occupied(region, obstacles):
    m = config.LANDING_PROXIMITY_MARGIN_PX
    rx1, ry1, rx2, ry2 = region.x1 - m, region.y1 - m, region.x2 + m, region.y2 + m
    reg_area = max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)
    for o in obstacles:
        inter = _inter(rx1, ry1, rx2, ry2, o)
        if inter <= config.LANDING_MIN_OVERLAP_PX2:
            continue
        if config.LANDING_OCC_ANY_OVERLAP:
            return True
        ocx, ocy = 0.5 * (o.x1 + o.x2), 0.5 * (o.y1 + o.y2)
        center_in = (rx1 <= ocx <= rx2) and (ry1 <= ocy <= ry2)
        ao = _area(o)
        if (center_in
                or (ao > 0 and inter / ao >= config.LANDING_OCC_OBJ_FRAC)
                or (reg_area > 0 and inter / reg_area >= config.LANDING_OCC_REGION_FRAC)):
            return True
    return False


def assign_landing(dets, frame_wh=None, margin=None):
    W, H = frame_wh if frame_wh else (config.FRAME_W, config.FRAME_H)
    m = config.LANDING_BORDER_MARGIN_PX if margin is None else margin
    obstacles = [d for d in dets if d.team_cls in config.LANDING_OBSTACLE_CLASSES]
    for r in dets:
        if r.team_cls not in (config.UAP, config.UAI):
            continue
        if not _fully_in_frame(r, W, H, m):
            r.landing_status = "0"
        elif _is_occupied(r, obstacles):
            r.landing_status = "0"
        else:
            r.landing_status = "1"


def finalize_statuses(dets, frame_wh=None, margin=None):
    for d in dets:
        if d.team_cls == config.TASIT:
            if d.moving_status not in ("0", "1"):
                d.moving_status = "0"      # tracker yazmadiysa varsayilan Sabit
            d.landing_status = "-1"
        elif d.team_cls in (config.UAP, config.UAI):
            d.moving_status = "-1"
            # landing asagida tum sahne uzerinden hesaplanir
        else:  # INSAN
            d.moving_status = "-1"
            d.landing_status = "-1"
    assign_landing(dets, frame_wh=frame_wh, margin=margin)
    return dets
