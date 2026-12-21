"""Ön işleme: modalite algıla (RGB/termal), undistort, gri tonlamaya çevir.

process() artık üçlü döndürür: (gray, modality, K_rect)
  - gray    : takip için tek kanallı görüntü (undistort sonrası)
  - modality: "rgb" veya "thermal"
  - K_rect  : undistort sonrası geçerli kamera matrisi (HomographyDecomposer bunu kullanmalı)

use_undistort=False ise K_rect = orijinal K (karşılaştırma koşumları için).
"""
import numpy as np
import cv2

from config import CFG, get_intrinsics, CameraIntrinsics


class PreProcessor:
    def __init__(self, cfg=CFG):
        self.cfg = cfg
        self._clahe = cv2.createCLAHE(
            clipLimit=cfg.modality.thermal_clahe_clip,
            tileGridSize=(cfg.modality.thermal_clahe_grid,) * 2,
        )
        # İlk karede hesaplanır, aynı modalite/boyut geldiği sürece yeniden kullanılır.
        self._undistort_cache: dict = {}   # (modality, h, w) -> (K_rect, map1, map2)

    @staticmethod
    def detect_modality(image: np.ndarray) -> str:
        """Basit sezgi: tek kanal ya da kanallar neredeyse aynıysa termal say.

        TODO: örnek termal veriyle eşik/kuralı doğrula; gerekirse meta-bilgiden al.
        """
        if image.ndim == 2 or image.shape[2] == 1:
            return "thermal"
        b, g, r = cv2.split(image[:, :, :3])
        diff = np.mean(np.abs(b.astype(int) - g) + np.abs(g.astype(int) - r))
        return "thermal" if diff < 5.0 else "rgb"

    def _get_undistort_maps(self, intr: CameraIntrinsics,
                            h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(K_rect, map1, map2) hesapla; aynı boyut için önbellekten döndür."""
        key = (id(intr), h, w)
        if key not in self._undistort_cache:
            K_rect, roi = cv2.getOptimalNewCameraMatrix(
                intr.K, intr.dist, (w, h), alpha=0, newImgSize=(w, h)
            )
            map1, map2 = cv2.initUndistortRectifyMap(
                intr.K, intr.dist, None, K_rect, (w, h), cv2.CV_32FC1
            )
            self._undistort_cache[key] = (K_rect, map1, map2)
        return self._undistort_cache[key]

    def undistort(self, image: np.ndarray, intr: CameraIntrinsics
                  ) -> tuple[np.ndarray, np.ndarray]:
        """Görüntüyü düzelt; (düzeltilmiş_görüntü, K_rect) döndür."""
        h, w = image.shape[:2]
        K_rect, map1, map2 = self._get_undistort_maps(intr, h, w)
        rectified = cv2.remap(image, map1, map2, interpolation=cv2.INTER_LINEAR)
        return rectified, K_rect

    def to_gray(self, image: np.ndarray, modality: str) -> np.ndarray:
        """Takip için tek kanallı, kontrastı uygun görüntü üretir."""
        if image.ndim == 3 and image.shape[2] >= 3:
            gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
        else:
            gray = image if image.ndim == 2 else image[:, :, 0]
        gray = gray.astype(np.uint8)
        if modality == "thermal":
            gray = self._clahe.apply(gray)
        return gray

    def process(self, image: np.ndarray) -> tuple[np.ndarray, str, np.ndarray]:
        """Ana giriş noktası.

        Döndürür: (gray, modality, K_rect)
        """
        modality = self.detect_modality(image)
        intr = get_intrinsics(modality, image.shape)

        if self.cfg.modality.use_undistort:
            image, K_rect = self.undistort(image, intr)
        else:
            K_rect = intr.K

        gray = self.to_gray(image, modality)
        return gray, modality, K_rect
