"""Özellik takibi: Shi-Tomasi köşeleri + piramidal Lucas-Kanade.

Arayüz tek: track(prev_gray, curr_gray, mask) -> (pts_prev, pts_curr).
Özellik azsa (deniz/tek doku) çağıran taraf DenseFlowTracker'a düşebilir.
İki tracker da aynı arayüzü paylaşır, yer değiştirebilirler.
"""
import numpy as np
import cv2

from config import CFG


class FeatureTracker:
    def __init__(self, cfg=CFG):
        self.t = cfg.tracking

    def detect(self, gray: np.ndarray,
               mask: np.ndarray | None = None) -> np.ndarray | None:
        """Anahtar kare için Shi-Tomasi köşe tespiti. Shape (N,1,2) döndürür."""
        pts = cv2.goodFeaturesToTrack(
            gray, maxCorners=self.t.max_corners,
            qualityLevel=self.t.quality_level, minDistance=self.t.min_distance,
            mask=mask,
        )
        return pts  # None veya (N,1,2) float32

    def track_pts(self, pts0: np.ndarray, kf_gray: np.ndarray,
                  curr_gray: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Verilen kf noktalarını curr_gray'e LK ile takip et.
        pts0: (N,1,2) veya (N,2) float32 — anahtar karedeki noktalar.
        """
        p0 = pts0.reshape(-1, 1, 2).astype(np.float32)
        p1, status, _ = cv2.calcOpticalFlowPyrLK(
            kf_gray, curr_gray, p0, None,
            winSize=(self.t.lk_win_size, self.t.lk_win_size),
            maxLevel=self.t.lk_max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        ok = status.ravel() == 1
        p0_ok = p0[ok].reshape(-1, 2)
        p1_ok = p1[ok].reshape(-1, 2)
        if len(p0_ok) < self.t.min_tracked_points:
            return None, None
        return p0_ok, p1_ok

    def track(self, prev_gray: np.ndarray, curr_gray: np.ndarray,
              mask: np.ndarray | None = None):
        """mask: takipten hariç tutulacak bölgeler (örn. YOLO araç kutuları) için
        0 olan pikseller. Hareketli nesneleri eleyip statik sahne varsayımını korur.
        """
        pts0 = cv2.goodFeaturesToTrack(
            prev_gray, maxCorners=self.t.max_corners,
            qualityLevel=self.t.quality_level, minDistance=self.t.min_distance,
            mask=mask,
        )
        if pts0 is None or len(pts0) < self.t.min_tracked_points:
            return None, None

        pts1, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, pts0, None,
            winSize=(self.t.lk_win_size, self.t.lk_win_size),
            maxLevel=self.t.lk_max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        ok = status.ravel() == 1
        p0, p1 = pts0[ok].reshape(-1, 2), pts1[ok].reshape(-1, 2)
        if len(p0) < self.t.min_tracked_points:
            return None, None
        return p0, p1


class DenseFlowTracker:
    """Farneback yoğun akış. Köşe yoksul karelerde yedek. Aynı arayüz.

    Akış alanından düzenli bir karşılık ızgarası örnekler -> homografi fit edilir.
    """

    def __init__(self, cfg=CFG, grid_step: int = 16):
        self.cfg = cfg
        self.grid_step = grid_step
        # Savunma 1b sayaci + son varyans (esik kalibrasyonu icin teshis)
        self.low_variance_count = 0
        self.last_flow_variance: float | None = None

    def track(self, prev_gray, curr_gray, mask=None):
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None,
            pyr_scale=0.5, levels=3, winsize=21,
            iterations=3, poly_n=7, poly_sigma=1.5, flags=0,
        )
        # Savunma 1b: akış alanı neredeyse sabitse (varyans ~ 0) sahnede
        # takip edilebilir doku yok demektir (örn. su üstü); Farneback'in
        # ürettiği düz alan sahte-kimlik H'ye yol açar. H fit etmeye hiç
        # çalışma, doğrudan takip kaybı say.
        flow_var = float(flow[..., 0].var() + flow[..., 1].var())
        self.last_flow_variance = flow_var
        if flow_var < self.cfg.robustness.min_flow_variance:
            self.low_variance_count += 1
            return None, None

        h, w = prev_gray.shape
        ys, xs = np.mgrid[self.grid_step:h:self.grid_step,
                          self.grid_step:w:self.grid_step]
        p0 = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32)
        fx = flow[ys.ravel(), xs.ravel(), 0]
        fy = flow[ys.ravel(), xs.ravel(), 1]
        p1 = p0 + np.stack([fx, fy], axis=1)
        if mask is not None:
            keep = mask[ys.ravel(), xs.ravel()] > 0
            p0, p1 = p0[keep], p1[keep]
        return p0, p1
