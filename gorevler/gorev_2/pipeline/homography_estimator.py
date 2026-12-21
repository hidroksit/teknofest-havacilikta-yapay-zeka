"""Homografi kestirimi: findHomography + RANSAC.

Düzlemsel sahnenin (zemin) doğru modeli homografidir; Essential Matrix gibi
düzlemde dejenere olmaz. RANSAC, yerdeki hareketli araçları/yanlış eşleşmeleri eler.
"""
import numpy as np
import cv2

from config import CFG


class HomographyEstimator:
    def __init__(self, cfg=CFG):
        self.h = cfg.homography

    def estimate(self, pts_prev: np.ndarray, pts_curr: np.ndarray):
        """Döndürür: (H_pixel 3x3, inlier_mask) ya da yetersizse (None, None)."""
        H, mask = cv2.findHomography(
            pts_prev, pts_curr, method=cv2.RANSAC,
            ransacReprojThreshold=self.h.ransac_reproj_threshold,
        )
        if H is None:
            return None, None
        inliers = int(mask.sum()) if mask is not None else 0
        if inliers < self.h.min_inliers:
            return None, None
        mask = mask.ravel().astype(bool)

        if self.h.refine_homography:
            H2, mask2 = self._refine(H, pts_prev, pts_curr, mask)
            if H2 is not None:
                return H2, mask2

        return H, mask

    def _refine(self, H, pts_prev, pts_curr, mask):
        """İkinci geçiş: inlier'ların reprojection hatasını hesapla, en kötü
        %drop_frac'i at, kalanlarla least-squares yeniden fit."""
        p0 = pts_prev[mask].reshape(-1, 2).astype(np.float64)
        p1 = pts_curr[mask].reshape(-1, 2).astype(np.float64)

        # H ile p0'ı projekte et, hatayı ölç
        ones = np.ones((len(p0), 1))
        proj = (H @ np.hstack([p0, ones]).T).T
        proj = proj[:, :2] / proj[:, 2:3]
        err = np.linalg.norm(proj - p1, axis=1)

        keep_n = int(len(err) * (1.0 - self.h.refine_drop_frac))
        if keep_n < self.h.min_inliers:
            return None, None
        keep_idx = np.argsort(err)[:keep_n]

        p0_k = p0[keep_idx].astype(np.float32)
        p1_k = p1[keep_idx].astype(np.float32)
        H2, _ = cv2.findHomography(p0_k, p1_k, method=0)   # least-squares
        if H2 is None:
            return None, None

        # Yeni inlier maskesi: orijinal indeks uzayına geri eşle
        inlier_positions = np.flatnonzero(mask)
        mask2 = np.zeros(len(pts_prev), dtype=bool)
        mask2[inlier_positions[keep_idx]] = True
        return H2, mask2
