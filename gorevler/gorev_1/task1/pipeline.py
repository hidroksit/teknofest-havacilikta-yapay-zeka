"""Gorev 1 giris noktasi.

Birlestiren kisi TEK bir Task1Pipeline ornegini BIR KEZ kurar (main.py'de model bir
kez kurulur gibi), sonra her kare icin process() cagirir. Tracker/homografi state'i
bu ornek uzerinde yasar -> kareler arasi sureklilik korunur.

Kullanim (birlestirici tarafinda):

    from task1 import Task1Pipeline
    self.task1 = Task1Pipeline()                     # __init__: modeli bir kez yukler

    dets = self.task1.process(                        # her kare
        frame_bgr=frame,                              # np.ndarray BGR (yoksa frame_path ver)
        image_url=prediction.image_url,
        video_name=prediction.video_name,
    )
    for d in dets:
        prediction.add_detected_object(DetectedObject(
            (d.team_cls,), d.landing_status, d.moving_status, d.x1, d.y1, d.x2, d.y2))
"""
import re
from . import config
from .frame_context import FrameContext
from .detector import build_detector
from .postprocess import class_agnostic_nms, collapse_and_finalize
from .tracking import Tracker
from .logic import finalize_statuses

_NUM = re.compile(r"(\d+)")


class Task1Pipeline:
    def __init__(self):
        self.detector = build_detector()   # best.pt bir kez yuklenir
        self.tracker = Tracker()

    @staticmethod
    def _frame_no(image_url):
        nums = _NUM.findall(image_url or "")
        return int(nums[-1]) if nums else -1

    def process(self, *, frame_bgr=None, frame_path=None, image_url="", video_name=""):
        """Bir kareyi isle -> list[Detection].

        frame_bgr : np.ndarray BGR (onerilen; kare zaten bellekteyse tekrar okunmaz)
        frame_path: alternatif; disktan lazy okunur
        image_url : kare kimligi (kare no + tekrar-kare tespiti)
        video_name: oturum kimligi (degisince motion state sifirlanir)
        """
        ctx = FrameContext(
            image_url=image_url, video_name=video_name,
            frame_bgr=frame_bgr, frame_path=frame_path,
            frame_no=self._frame_no(image_url),
        )
        raw = self.detector.infer(ctx)                      # best.pt (+opsiyonel SAHI)
        # raw = class_agnostic_nms(raw, config.IOU_THRES)   # KAPATILDI (kullanici istegi)
        #   NOT: README bu NMS'in collapse sonrasi cift-kutu cezasini onledigini
        #   soyluyor; kapali iken fazladan/cakisan kutu artabilir ve sartname birden
        #   fazla kutuyu cezalandirir (Ornek 4). gorev1_degerlendirme.py ile acik vs
        #   kapali mAP/F1'i olcup teyit et; kotulesirse bu satiri geri ac.
        dets = collapse_and_finalize(raw)                   # RawDet -> Detection
        if config.ENABLE_TRACKING:
            dets = self.tracker.update(dets, ctx)           # taşit moving_status
        dets = finalize_statuses(dets)                      # landing + status araliklari
        return dets
