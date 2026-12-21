"""BIRLESTIRICI ICIN ENTEGRASYON ORNEGI (bu dosya calistirilmaz, referanstir).

Gorev 1 paketi 'task1' tek bir giris noktasi sunar: Task1Pipeline.
Birlestirici bunu resmi src/object_detection_model.py icine SU SEKILDE takar.
task2/task3 kodlarina DOKUNULMAZ; bu blok yalniz Gorev 1 kismini doldurur.
"""

# -----------------------------------------------------------------------------
# 1) object_detection_model.py basina import ekle
# -----------------------------------------------------------------------------
import cv2
from task1 import Task1Pipeline
# Resmi dosya bunlari zaten import eder:
# from .detected_object import DetectedObject


# -----------------------------------------------------------------------------
# 2) ObjectDetectionModel.__init__ icine (BIR KEZ kurulur)
# -----------------------------------------------------------------------------
def _example_init(self):
    self.task1 = Task1Pipeline()          # best.pt burada bir kez yuklenir


# -----------------------------------------------------------------------------
# 3) detect() icinde Gorev 1 blogu
#    frame_image_path arayuzun indirdigi kare yolu; kareyi bir kez okuyup
#    hem Task1'e hem (isterlerse) Task2/Task3'e verebilirler.
# -----------------------------------------------------------------------------
def _example_detect_task1(self, prediction, frame_image_path):
    frame_bgr = cv2.imread(frame_image_path, cv2.IMREAD_COLOR)

    dets = self.task1.process(
        frame_bgr=frame_bgr,                     # np.ndarray BGR (yoksa frame_path=... ver)
        image_url=prediction.image_url,          # kare kimligi
        video_name=prediction.video_name,        # oturum kimligi (motion reset icin sart)
    )

    for d in dets:
        prediction.add_detected_object(DetectedObject(
            (d.team_cls,),          # TUPLE sart: sunucu int(cls[0])+1 yapar -> Tasit=1..UAI=4
            d.landing_status,       # "1"/"0"/"-1"  (yalniz UAP/UAI 1/0)
            d.moving_status,        # "1"/"0"/"-1"  (yalniz Tasit 1/0)
            d.x1, d.y1, d.x2, d.y2,
        ))
    # ... TASK 2 ve TASK 3 kodu burada kalir (bu pakete ait degil) ...
    return prediction
