"""Çerçeve hizalama (Umeyama/Kabsch) — 2. fotoğraftaki yön/flip problemini çözer.

İlk 450 karede hem VO yörüngesi hem GT var. Aralarındaki sabit benzerlik
dönüşümünü çözeriz:
    p_gt ≈ s * R_align * p_vo + t_align
d ile zaten metrik yaptığımız için s ≈ 1 çıkmalı. Çıkmıyorsa d kalibrasyonu
bozuk demektir (ücretsiz sağlama). R_align dönme + aynalamayı (flip) yakalar.
"""
import numpy as np


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """src, dst: (N,3). Döndürür (s, R 3x3, t 3,) öyle ki dst ≈ s R src + t."""
    n, dim = src.shape
    mu_src, mu_dst = src.mean(0), dst.mean(0)
    sc, dc = src - mu_src, dst - mu_dst

    cov = (dc.T @ sc) / n
    U, D, Vt = np.linalg.svd(cov)

    S = np.eye(dim)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1.0  # uygun (reflection'sız) rotasyonu garanti et

    R = U @ S @ Vt
    if with_scale:
        var_src = (sc ** 2).sum() / n
        s = float((D * np.diag(S)).sum() / var_src) if var_src > 1e-12 else 1.0
    else:
        s = 1.0
    t = mu_dst - s * R @ mu_src
    return s, R, t


class FrameAligner:
    def __init__(self):
        self.s = 1.0
        self.R = np.eye(3)
        self.t = np.zeros(3)
        self.calibrated = False

    def solve(self, vo_positions: np.ndarray, gt_positions: np.ndarray,
              with_scale: bool = True):
        """vo_positions, gt_positions: (N,3) eşlenik yörünge noktaları (ilk 450)."""
        self.s, self.R, self.t = umeyama(vo_positions, gt_positions, with_scale)
        self.calibrated = True
        return self.s, self.R, self.t

    def apply(self, p_vo: np.ndarray) -> np.ndarray:
        """VO konumunu yarışma dünya çerçevesine taşı."""
        if not self.calibrated:
            return p_vo
        return self.s * (self.R @ p_vo) + self.t
