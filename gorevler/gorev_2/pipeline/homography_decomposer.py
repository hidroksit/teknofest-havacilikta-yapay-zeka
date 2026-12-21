"""Homografi ayristirma: H_piksel -> {R, t/d, n}.

cv2.decomposeHomographyMat(H_piksel, K) en fazla 4 cozum verir. Dondurulen
oteleme t/d'dir (metrik oteleme / duzlem uzakligi). Dogru cozume inmek icin:
  1) filterHomographyDecompByVisibleRefpoints -> gorunurluk (cheirality) ile ele
  2) n_z < 0 olan adaylarda n ve t birlikte cevrilerek n_z >= 0 garantilenir
  3) kalanlardan n_z'si en buyuk olani sec (normal optik eksene en paralel)
  4) guvenlik: |n_z| < 0.8 ise tum cozumler icinde en iyi n_z'yi zorla

UYARI: OpenCV'nin isaret/olcek konvansiyonunda ince noktalar var.
tests/test_decomposition.py bunu sentetik hareketle DOGRULAR; koda guvenmeden
once o testi calistir.
"""
import numpy as np
import cv2

from config import CFG


class HomographyDecomposer:
    def __init__(self, cfg=CFG, K: np.ndarray | None = None):
        self.cfg = cfg
        if K is not None:
            self.K = K
        else:
            from config import INTRINSICS_RGB_1080P
            self.K = INTRINSICS_RGB_1080P.K
        self.expected_n = cfg.homography.expected_normal
        self._diag_count = 0
        self.last_H_pixel: np.ndarray | None = None
        # Savunma 1a sayacı: sifir cozum ya da tum cozumlerde ||t/d|| ~ 0
        self.degenerate_count = 0

    def decompose(self, H_pixel: np.ndarray,
                  pts_prev: np.ndarray | None = None,
                  pts_curr: np.ndarray | None = None):
        """Dondurur: (R_rel 3x3, t_over_d (3,), n (3,)) ya da (None, None, None)."""
        self.last_H_pixel = H_pixel
        num, Rs, Ts, Ns = cv2.decomposeHomographyMat(H_pixel, self.K)
        if num == 0:
            self.degenerate_count += 1
            return None, None, None

        # Savunma 1a: tum cozumlerde ||t/d|| ~ 0 ise H sahte-guvenli (~kimlik);
        # su ustu gibi doku yoksul sahnelerde LK/Farneback sifir-akis uydurur.
        # Boyle bir H'yi kabul etmek pozu dondurur; reddet -> takip kaybi.
        max_t_norm = max(float(np.linalg.norm(np.asarray(Ts[i]).ravel()))
                         for i in range(num))
        if max_t_norm < self.cfg.robustness.degenerate_t_norm:
            self.degenerate_count += 1
            return None, None, None

        candidates = list(range(num))
        n_after_filter = num

        # 1) Gorunurluk filtresi (noktalar verildiyse)
        if pts_prev is not None and pts_curr is not None and num > 1:
            p0 = pts_prev.reshape(-1, 1, 2).astype(np.float32)
            p1 = pts_curr.reshape(-1, 1, 2).astype(np.float32)
            possible = cv2.filterHomographyDecompByVisibleRefpoints(
                np.array(Rs), np.array(Ns), p0, p1)
            if possible is not None and len(possible) > 0:
                candidates = [int(i) for i in possible.ravel()]
                n_after_filter = len(candidates)

        # 2) n_z < 0 olan adaylarda n ve t'yi birlikte cevir.
        #    H = R + (1/d) t n^T degismez: (-t)(-n)^T = t n^T.
        #    Boylece tum adaylar n_z >= 0 garantili; isaretli dot yerine saf n_z
        #    karsilastirmasi yapabiliriz.
        Rs_c = [np.array(Rs[i], dtype=np.float64) for i in range(num)]
        Ts_c = [np.array(Ts[i], dtype=np.float64).ravel() for i in range(num)]
        Ns_c = [np.array(Ns[i], dtype=np.float64).ravel() for i in range(num)]
        for i in candidates:
            if Ns_c[i][2] < 0:
                Ns_c[i] = -Ns_c[i]
                Ts_c[i] = -Ts_c[i]

        # 3) Adaylar icinden n_z'si en buyuk olani sec.
        best, best_nz = candidates[0], -np.inf
        for i in candidates:
            nz = float(Ns_c[i][2])
            if nz > best_nz:
                best, best_nz = i, nz

        R = Rs_c[best]
        t_over_d = Ts_c[best]
        n = Ns_c[best]

        # 4) Guvenlik: |n_z| < 0.8 ise (>30 derece sapma) tum cozumler icinde
        #    en iyi n_z'ye gec.
        if abs(n[2]) < 0.8:
            for i in range(num):
                n_i = Ns_c[i].copy() if i in candidates else np.array(Ns[i], dtype=np.float64).ravel()
                t_i = Ts_c[i].copy() if i in candidates else np.array(Ts[i], dtype=np.float64).ravel()
                if n_i[2] < 0:
                    n_i, t_i = -n_i, -t_i
                if n_i[2] > abs(n[2]):
                    best, n, t_over_d = i, n_i, t_i
                    R = np.array(Rs[best], dtype=np.float64)

        if self._diag_count < 22:
            print(f"  [DECOMP #{self._diag_count:02d}] toplam={num} filtre_sonrasi={n_after_filter} "
                  f"secilen={best}  n={np.round(n,3)}  t/d={np.round(t_over_d,5)}")
        self._diag_count += 1

        return R, t_over_d, n
