import abc, logging
from .schema import RawDet
from . import config


class BaseDetector(abc.ABC):
    @abc.abstractmethod
    def infer(self, ctx):
        """ctx: FrameContext -> list[RawDet]"""
        raise NotImplementedError


class YoloSahiDetector(BaseDetector):
    """Egitilmis YOLO (best.pt) + opsiyonel SAHI tiling.

    best.pt sinif haritasi OLCULDU: {0:tasit,1:insan,2:uap,3:uai} -> team_cls ile
    birebir ayni (identity). Model farkli sirada egitilirse config.MODEL_CLS_MAP ile
    burada eslenir; haritada olmayan model sinifi atilir.
    """
    def __init__(self, weights_path, use_sahi=False):
        self.weights_path = weights_path
        self.use_sahi = use_sahi
        self._sahi_model = None
        from ultralytics import YOLO
        self.model = YOLO(weights_path)
        logging.info("YOLO yuklendi: %s (names=%s)", weights_path, self.model.names)
        if self.use_sahi:
            self._init_sahi()

    def _init_sahi(self):
        try:
            from sahi import AutoDetectionModel
            self._sahi_model = AutoDetectionModel.from_pretrained(
                model_type="ultralytics",
                model=self.model,
                confidence_threshold=config.CONF_THRES,
                image_size=config.INFER_IMGSZ,
                device=config.DEVICE,
            )
            logging.info("SAHI hazir (tile=%s overlap=%s).", config.SAHI_TILE, config.SAHI_OVERLAP)
        except Exception as e:
            logging.warning("SAHI baslatilamadi (%s); duz predict'e dusuluyor.", e)
            self._sahi_model = None

    @staticmethod
    def _map_cls(model_cls):
        return config.MODEL_CLS_MAP.get(int(model_cls), None)

    def infer(self, ctx):
        img = ctx.image                             # BGR
        if img is None:
            logging.error("Kare okunamadi: %s", ctx.image_path or ctx.image_url)
            return []
        if self.use_sahi and self._sahi_model is not None:
            return self._infer_sahi(img)
        return self._infer_plain(img)

    def _infer_plain(self, img):
        res = self.model.predict(
            img, imgsz=config.INFER_IMGSZ, conf=config.CONF_THRES,
            iou=config.MODEL_NMS_IOU, device=config.DEVICE, verbose=False,
        )[0]
        out = []
        if res.boxes is None:
            return out
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        clsv = res.boxes.cls.cpu().numpy()
        for (x1, y1, x2, y2), s, c in zip(xyxy, conf, clsv):
            team_cls = self._map_cls(c)
            if team_cls is None:
                continue
            out.append(RawDet(float(x1), float(y1), float(x2), float(y2),
                              float(s), team_cls, sub_cls=int(c)))
        return out

    def _infer_sahi(self, img):
        from sahi.predict import get_sliced_prediction
        result = get_sliced_prediction(
            img[:, :, ::-1], self._sahi_model,
            slice_height=config.SAHI_TILE, slice_width=config.SAHI_TILE,
            overlap_height_ratio=config.SAHI_OVERLAP, overlap_width_ratio=config.SAHI_OVERLAP,
            perform_standard_pred=True, verbose=0,
        )
        out = []
        for op in result.object_prediction_list:
            team_cls = self._map_cls(op.category.id)
            if team_cls is None:
                continue
            b = op.bbox
            out.append(RawDet(float(b.minx), float(b.miny), float(b.maxx), float(b.maxy),
                              float(op.score.value), team_cls, sub_cls=int(op.category.id)))
        return out


def build_detector():
    return YoloSahiDetector(config.WEIGHTS_PATH, config.USE_SAHI)
