from .schema import RawDet, Detection
from . import config


def _iou(a, b):
    ix1 = max(a.x1, b.x1); iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2); iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1); ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (a.x2 - a.x1) * (a.y2 - a.y1)
    area_b = (b.x2 - b.x1) * (b.y2 - b.y1)
    return inter / (area_a + area_b - inter + 1e-9)


def class_agnostic_nms(dets, iou_thres):
    """Sinif-bagimsiz NMS -- collapse'tan ONCE, boylece alt-siniflarin ust uste
    kutularindan kaynaklanan cift-kutu cezasi onlenir."""
    dets = sorted(dets, key=lambda d: d.score, reverse=True)
    kept = []
    for d in dets:
        if all(_iou(d, k) < iou_thres for k in kept):
            kept.append(d)
    return kept


def collapse_and_finalize(raw_dets):
    """RawDet -> Detection. Sub-sinif zaten team_cls'e collapse edilmis kabul edilir."""
    return [
        Detection(d.x1, d.y1, d.x2, d.y2, d.team_cls,
                  config.CLASS_NAMES[d.team_cls], score=d.score)
        for d in raw_dets
    ]
