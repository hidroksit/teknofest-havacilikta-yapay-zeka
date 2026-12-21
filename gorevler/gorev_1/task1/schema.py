from dataclasses import dataclass


@dataclass
class RawDet:
    """Ham dedektor ciktisi (collapse oncesi)."""
    x1: float; y1: float; x2: float; y2: float
    score: float
    team_cls: int          # 0..3
    sub_cls: int = -1       # ince taneli model id (opsiyonel, 7-sinif deneyi icin)


@dataclass
class Detection:
    """Gorev 1'in DIS ciktisi -- birlestiren kisi bunu okur.

    team_cls    : 0=Tasit 1=Insan 2=UAP 3=UAI  (arayuze verirken +1 kaydirilir)
    class_name  : "Tasit"/"Insan"/"UAP"/"UAI"
    x1,y1,x2,y2 : orijinal kare pikselinde xyxy
    landing_status: "1" inilebilir | "0" inilemez | "-1" inis alani degil
                    (yalniz UAP/UAI 1/0 tasir; Tasit/Insan daima "-1")
    moving_status : "1" hareketli | "0" sabit | "-1" tasit degil
                    (yalniz Tasit 1/0 tasir; Insan/UAP/UAI daima "-1")
    track_id      : ByteTrack kimligi (yalniz taşit; yoksa -1)
    score         : dedektor guveni
    """
    x1: float; y1: float; x2: float; y2: float
    team_cls: int
    class_name: str
    landing_status: str = "-1"
    moving_status: str = "-1"
    track_id: int = -1
    score: float = 0.0
