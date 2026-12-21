"""Metrik ölçek — drift'in asıl panzehiri.

Ayrıştırma t/d verir. Sağlık=1 penceresinde GT ile gerçek metrik ötelemeyi
bildiğimizden düzlem uzaklığı d'yi büyüklük oranından kalibre ederiz:

    d = || Δp_gt || / || t/d ||

Bu sadece büyüklük; yönelim hizalamasına ihtiyaç yok. Sonra t_metrik = (t/d) * d.
d = irtifa (AGL) olduğu için ölçeği fiziksel niceliğe bağlarız -> ölçek drift'i ölür.
"""
import numpy as np

from config import CFG


class ScaleEstimator:
    def __init__(self, cfg=CFG):
        self.cfg = cfg
        self._d_samples: list[float] = []
        self.d: float | None = None  # kalibre edilmiş düzlem uzaklığı (irtifa)

    def add_calibration_pair(self, t_over_d: np.ndarray, gt_delta: np.ndarray):
        """Sağlık=1 olan ardışık çift için bir d örneği biriktir.

        gt_delta = p_gt(k) - p_gt(k-1)  (metre)
        """
        s = float(np.linalg.norm(t_over_d))
        if s < 1e-9:
            return
        d = float(np.linalg.norm(gt_delta)) / s
        if np.isfinite(d) and d > 0:
            self._d_samples.append(d)

    def finalize(self) -> float | None:
        """Kalibrasyon penceresi bitince sağlam d (medyan) üret."""
        if not self._d_samples:
            return None
        self.d = float(np.median(self._d_samples))
        return self.d

    def to_metric(self, t_over_d: np.ndarray, n: np.ndarray | None = None) -> np.ndarray:
        """t/d -> metrik öteleme. İrtifa sabit değilse d'yi propagate eder."""
        if self.d is None:
            raise RuntimeError("Önce finalize() ile d kalibre edilmeli")

        t_metric = t_over_d * self.d

        if not self.cfg.scale.constant_altitude and n is not None:
            # Normal-bileşeni metrik irtifa değişimini verir: Δd = (t/d · n) * d
            delta_d = float(np.dot(t_over_d, n)) * self.d
            # TODO: işaret konvansiyonunu sentetik testle doğrula (z-down!).
            self.d = max(1e-3, self.d - delta_d)

        return t_metric

    def reset_to(self, d_value: float):
        """Re-anchor sırasında (sağlık 1'e dönünce) d'yi tazele."""
        self.d = d_value
