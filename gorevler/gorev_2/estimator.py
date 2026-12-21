"""Kestirim orkestratörü.

İki estimator:
  - BaselineEstimator: ölçüm koşumunu HEMEN çalıştırmak için (RMSE tabanı).
    Denied karelerde son bilinen referansı döndürür (drone yerinde sayıyor varsayımı).
  - PositionEstimator: homografi-VO + irtifa ölçeği + Umeyama + zincirleme + re-anchor.

PositionEstimator ince bir orkestratördür; tüm iş pipeline bileşenlerinde.
Yeni bir yöntem eklemek = ilgili bileşeni değiştirmek; bu dosya sabit kalır.
"""
from collections import deque

import numpy as np

from config import CFG, WARMUP_FRAMES, HEALTHY_FRAMES
from data.session_data import FramePacket, PositionEstimate
from pipeline.preprocessor import PreProcessor
from pipeline.feature_tracker import FeatureTracker, DenseFlowTracker
from pipeline.homography_estimator import HomographyEstimator
from pipeline.homography_decomposer import HomographyDecomposer
from pipeline.scale_estimator import ScaleEstimator
from pipeline.pose_accumulator import PoseAccumulator
from pipeline.frame_aligner import FrameAligner


class BaselineEstimator:
    """En basit taban. Koşumu doğrulamak ve RMSE referansı almak için."""

    def __init__(self, cfg=CFG):
        self._last = np.zeros(3)

    def process(self, packet: FramePacket) -> PositionEstimate:
        if packet.index < WARMUP_FRAMES:
            return PositionEstimate.nan(packet.frame_id)
        if packet.ref_translation is not None:
            self._last = packet.ref_translation.copy()
        return PositionEstimate(packet.frame_id, self._last.copy())


class PositionEstimator:
    def __init__(self, cfg=CFG):
        self.cfg = cfg
        self.pre = PreProcessor(cfg)
        self.tracker = FeatureTracker(cfg)
        self.dense = DenseFlowTracker(cfg)
        self.homo = HomographyEstimator(cfg)
        self.decomp: HomographyDecomposer | None = None   # ilk karede K belli olunca kurulur
        self.scale = ScaleEstimator(cfg)
        self.accum = PoseAccumulator()
        self.aligner = FrameAligner()

        self.prev_gray: np.ndarray | None = None
        self._last_ref: np.ndarray | None = None
        self._calibrated = False
        self._calib_rel: list = []   # (R_rel, t_over_d, n) — kalibrasyon penceresi
        self._calib_gt: list = []    # eşlenik GT konumları
        self.tracking_loss_count: int = 0
        self.kf_fallback_count: int = 0
        self.reanchor_count: int = 0
        self.skip_applied_count: int = 0
        self.skip_skipped_count: int = 0

        # Savunma 2: son N sağlam karenin metrik hızları (VO çerçevesinde);
        # takip kaybında poz bu ortalama hızla ilerletilir (donma yerine).
        self._vel_hist: deque = deque(maxlen=cfg.robustness.bridge_window)
        self.bridge_count: int = 0
        self._bridge_run: int = 0   # ardışık köprülenen kare sayısı
        # Savunma 3: bant dışı Umeyama s uyarı sayacı
        self.calib_warn_count: int = 0
        # Teşhis: denied fazında kayıp yaşanan kare indeksleri
        self.loss_frames: list = []

        # Atlamalı-düzeltme geçmişi: denied fazında (gray, R, t) tuple'ları
        self._skip_hist: list = []

        # n istatistiği (teşhis) ve eğiklik düzeltmesi
        self.n_healthy: list = []   # healthy karelerde seçilen n'ler
        self.n_denied: list = []    # denied karelerde seçilen n'ler
        self._R_tilt: np.ndarray = np.eye(3)   # n_mean -> [0,0,1] rotasyonu
        self._diag_healthy: int = 0
        self._prev_health: int = 1

        # Keyframe durumu (denied fazında)
        self._kf_gray: np.ndarray | None = None
        self._kf_pts: np.ndarray | None = None   # (N,1,2) float32 — kf'de tespit edilen noktalar
        self._kf_R: np.ndarray = np.eye(3)
        self._kf_t: np.ndarray = np.zeros(3)
        self._kf_frames: int = 0   # bu keyframe'den kaç kare geçti

    # --- frame-to-frame VO adımı (healthy / fallback) ----------------------
    def _vo_step(self, gray, mask=None):
        p0, p1 = self.tracker.track(self.prev_gray, gray, mask)
        if p0 is None:
            p0, p1 = self.dense.track(self.prev_gray, gray, mask)
            if p0 is None or len(p0) < self.cfg.homography.min_inliers:
                return None
        H, inliers = self.homo.estimate(p0, p1)
        if H is None:
            return None
        if inliers is not None:
            p0, p1 = p0[inliers], p1[inliers]
        if self.decomp is None:
            return None
        return self.decomp.decompose(H, p0, p1)

    # --- keyframe'i kaydet --------------------------------------------------
    def _set_keyframe(self, gray: np.ndarray):
        self._kf_gray = gray
        self._kf_pts = self.tracker.detect(gray)   # (N,1,2) float32 veya None
        self._kf_R = self.accum.R.copy()
        self._kf_t = self.accum.t.copy()
        self._kf_frames = 0

    # --- keyframe -> curr doğrudan eşleme (büyük değil, max_frames ile sınırlı) --
    def _vo_step_kf(self, gray) -> tuple | None:
        """kf_gray -> curr_gray doğrudan LK + H + ayrıştırma.
        Döndürür: (R_kf2curr, t_od, n, n_inliers) veya None.
        """
        if self._kf_gray is None or self._kf_pts is None:
            return None

        # kf noktalarını curr'a doğrudan LK ile takip et
        from pipeline.feature_tracker import FeatureTracker
        p0, p1 = self.tracker.track_pts(self._kf_pts, self._kf_gray, gray)
        if p0 is None:
            # Yedek: yoğun akış (doku yoksul bölge)
            p0, p1 = self.dense.track(self._kf_gray, gray)
            if p0 is None or len(p0) < self.cfg.homography.min_inliers:
                return None

        H, inliers = self.homo.estimate(p0, p1)
        if H is None:
            return None
        if inliers is not None:
            p0, p1 = p0[inliers], p1[inliers]
        n_inliers = len(p1)

        if self.decomp is None:
            return None
        R, t_od, n = self.decomp.decompose(H, p0, p1)
        if R is None:
            return None
        return R, t_od, n, n_inliers

    # --- iki keyfi kare arası doğrudan VO ölçümü ----------------------------
    def _vo_between(self, gray_a, gray_b) -> tuple | None:
        """gray_a -> gray_b doğrudan H + ayrıştırma.
        Döndürür: (R, t_od, n, n_inliers) veya None."""
        p0, p1 = self.tracker.track(gray_a, gray_b)
        if p0 is None:
            return None
        H, inliers = self.homo.estimate(p0, p1)
        if H is None or self.decomp is None:
            return None
        if inliers is not None:
            p0, p1 = p0[inliers], p1[inliers]
        R, t_od, n = self.decomp.decompose(H, p0, p1)
        if R is None:
            return None
        return R, t_od, n, len(p1)

    # --- periyodik atlamalı-düzeltme (local BA'nın hafif ön hali) -----------
    def _skip_correction(self, gray):
        """Her `every` karede bir, `every` kare önceki kareyle doğrudan ölçüm
        yapıp zincir pozunu harmanla düzeltir."""
        sc = self.cfg.skip_correction
        gray_old, R_old, t_old = self._skip_hist[0]

        res = self._vo_between(gray_old, gray)
        if res is None or res[3] < sc.min_inliers or self.scale.d is None:
            self.skip_skipped_count += 1
            return

        R_d, t_od, n, _ = res
        t_metric = self.scale.to_metric(t_od, n)

        # Doğrudan poz: eski karenin pozu + göreli dönüşüm
        R_direct = R_d @ R_old
        t_direct = R_d @ t_old + t_metric
        p_direct = -R_direct.T @ t_direct

        p_chain = self.accum.position()
        p_blend = sc.alpha * p_direct + (1.0 - sc.alpha) * p_chain
        self.accum.reanchor(p_blend)   # yönelimi korur, konumu harmana çeker
        self.skip_applied_count += 1

    # --- kalibrasyonu bitir: d0 + Umeyama -----------------------------------
    def _finalize_calibration(self, force_lock: bool = True):
        """Savunma 3: Umeyama s beklenen bandın dışındaysa kalibrasyon
        kilitlenmez (force_lock=False, healthy fazda) — çift toplama sürer,
        s banda girince kilitlenir. Health=0'a geçilmişse (force_lock=True)
        uyarı loglanır ve eldekiyle devam edilir."""
        d0 = self.scale.finalize()
        if d0 is None:
            return
        self.scale.d = d0

        # Eğiklik düzeltmesi: kalibrasyon penceresindeki ortalama n'i [0,0,1]'e
        # döndüren rotasyonu hesapla (Rodrigues).
        if self.cfg.tilt_correction and self._calib_rel:
            import cv2
            n_mean = np.mean([n for (_, _, n) in self._calib_rel], axis=0)
            n_mean = n_mean / np.linalg.norm(n_mean)
            z_axis = np.array([0.0, 0.0, 1.0])
            axis = np.cross(n_mean, z_axis)
            s = np.linalg.norm(axis)
            angle = float(np.arccos(np.clip(np.dot(n_mean, z_axis), -1.0, 1.0)))
            if s > 1e-9 and angle > 1e-6:
                rvec = (axis / s) * angle
                self._R_tilt, _ = cv2.Rodrigues(rvec)
            print(f"[TILT] n_mean={np.round(n_mean, 4)}  sapma={np.degrees(angle):.3f} derece")

        self.accum = PoseAccumulator()
        vo_pos, gt_pos = [], []
        for (R_rel, t_od, n), gt in zip(self._calib_rel, self._calib_gt):
            self.accum.integrate(R_rel, self._R_tilt @ (t_od * d0))
            vo_pos.append(self.accum.position())
            gt_pos.append(gt)
        if len(vo_pos) >= 3:
            self.aligner.solve(np.array(vo_pos), np.array(gt_pos), with_scale=True)
            print(f"[CALIB] d0={d0:.4f}m  Umeyama s={self.aligner.s:.6f}  "
                  f"N_calib={len(vo_pos)}")
            s_lo, s_hi = self.cfg.robustness.umeyama_s_band
            if not (s_lo <= self.aligner.s <= s_hi):
                self.calib_warn_count += 1
                print(f"[CALIB UYARI] Umeyama s={self.aligner.s:.4f} bant "
                      f"[{s_lo}, {s_hi}] dışında — d kalibrasyonu şüpheli.")
                if not force_lock:
                    print("[CALIB UYARI] Kilitlenmedi; health=1 sürdükçe "
                          "çift toplamaya devam.")
                    return
        self._calibrated = True

    # --- savunma 2: takip kaybında sabit-hız köprüleme -----------------------
    def _bridge_loss(self):
        """Takip kaybı karesinde pozu son sağlam karelerin ortalama metrik
        hızıyla ilerlet (donma yerine). Yönelim korunur; kayıp bitince zincir
        köprülenen konumdan doğal olarak devam eder."""
        rb = self.cfg.robustness
        if not rb.bridge_on_loss or not self._vel_hist:
            return
        # Uzun kesintide sabit-hız ekstrapolasyonu sınırsız hata biriktirir;
        # sınır aşılınca donmaya dön (göl testi bulgusu).
        if self._bridge_run >= rb.bridge_max_frames:
            return
        v_mean = np.mean(self._vel_hist, axis=0)
        self.accum.reanchor(self.accum.position() + v_mean)
        self.bridge_count += 1
        self._bridge_run += 1

    def _reanchor(self, world_pos: np.ndarray):
        if not self.aligner.calibrated:
            return
        p_vo = self.aligner.R.T @ (world_pos - self.aligner.t) / self.aligner.s
        self.accum.reanchor(p_vo)
        self.reanchor_count += 1

    # --- ana giriş ----------------------------------------------------------
    def process(self, packet: FramePacket) -> PositionEstimate:
        gray, modality, K_rect = self.pre.process(packet.image)
        if self.decomp is None:
            self.decomp = HomographyDecomposer(self.cfg, K=K_rect)
        else:
            self.decomp.K = K_rect
        idx, fid = packet.index, packet.frame_id

        if idx < WARMUP_FRAMES:
            self.prev_gray = gray
            if packet.ref_translation is not None:
                self._last_ref = packet.ref_translation
            return PositionEstimate.nan(fid)

        if self.prev_gray is None:
            self.prev_gray = gray
            if packet.health_status == 1 and packet.ref_translation is not None:
                self._last_ref = packet.ref_translation
                return PositionEstimate(fid, packet.ref_translation.copy())
            return PositionEstimate.nan(fid)

        healthy = packet.health_status == 1

        if healthy:
            res = self._vo_step(gray)
            if res is not None and res[0] is not None:
                R_rel, t_od, n = res
                self.n_healthy.append(n.copy())
                if not self._calibrated and self._last_ref is not None \
                        and packet.ref_translation is not None:
                    gt_delta = packet.ref_translation - self._last_ref

                    if self._diag_healthy < 22:
                        print(f"[DIAG kare={idx:04d}] "
                              f"t/d=[{t_od[0]:+.5f}, {t_od[1]:+.5f}, {t_od[2]:+.5f}]  "
                              f"n=[{n[0]:+.4f}, {n[1]:+.4f}, {n[2]:+.4f}]  "
                              f"GT_delta=[{gt_delta[0]:+.4f}, {gt_delta[1]:+.4f}, {gt_delta[2]:+.4f}]")
                        if self._diag_healthy == 0 and self.decomp.last_H_pixel is not None:
                            H_orig = self.decomp.last_H_pixel
                            K = self.decomp.K
                            H_calib_rec = R_rel + np.outer(t_od, n)
                            H_pix_rec   = K @ H_calib_rec @ np.linalg.inv(K)
                            diff_norm = np.linalg.norm(H_pix_rec - H_orig)
                            print(f"  [SANITY] H fark normu = {diff_norm:.6f}")
                        self._diag_healthy += 1

                    self.scale.add_calibration_pair(t_od, gt_delta)
                    self._calib_rel.append((R_rel, t_od, n))
                    self._calib_gt.append(packet.ref_translation.copy())
                elif self._calibrated:
                    pos_before = self.accum.position()
                    self.accum.integrate(R_rel, self._R_tilt @ self.scale.to_metric(t_od, n))
                    self._vel_hist.append(self.accum.position() - pos_before)
                    self._bridge_run = 0

            # Savunma 3: garantili pencere doldu ama hâlâ healthy isek
            # kalibrasyonu denemeye başla; s bant dışıysa kilitlenmez ve
            # çift toplama sürer (bir sonraki karede yeniden denenir).
            if not self._calibrated and idx >= HEALTHY_FRAMES:
                self._finalize_calibration(force_lock=False)

            if self._calibrated and packet.ref_translation is not None:
                self._reanchor(packet.ref_translation)

            self.prev_gray = gray
            self._prev_health = 1
            self._skip_hist = []
            if packet.ref_translation is not None:
                self._last_ref = packet.ref_translation
            ref = self._last_ref if self._last_ref is not None else np.zeros(3)
            return PositionEstimate(fid, ref.copy())

        # --- denied (health == 0) -------------------------------------------
        if not self._calibrated:
            self._finalize_calibration()

        kf_cfg = self.cfg.keyframe

        if self.cfg.use_keyframe:
            # --- keyframe->curr mutlak poz ---
            if self._prev_health == 1:
                self._set_keyframe(self.prev_gray)

            res_kf = self._vo_step_kf(gray)
            if res_kf is not None and self.scale.d is not None:
                R_kf2curr, t_od, n, n_inliers = res_kf
                t_metric = self.scale.to_metric(t_od, n)
                self.accum.R = R_kf2curr @ self._kf_R
                self.accum.t = R_kf2curr @ self._kf_t + t_metric
                self._kf_frames += 1
                curr_pos = self.accum.position()
                kf_pos   = -self._kf_R.T @ self._kf_t
                dist_from_kf = float(np.linalg.norm(curr_pos - kf_pos))
                if (n_inliers < kf_cfg.min_inliers
                        or dist_from_kf > kf_cfg.max_dist_m
                        or self._kf_frames >= kf_cfg.max_frames):
                    self._set_keyframe(gray)
            else:
                self.kf_fallback_count += 1
                res_ff = self._vo_step(gray)
                if res_ff is not None and res_ff[0] is not None and self.scale.d is not None:
                    R_rel, t_od, n = res_ff
                    pos_before = self.accum.position()
                    self.accum.integrate(R_rel, self.scale.to_metric(t_od, n))
                    self._vel_hist.append(self.accum.position() - pos_before)
                    self._bridge_run = 0
                else:
                    self.tracking_loss_count += 1
                    self.loss_frames.append(idx)
                    self._bridge_loss()
                self._set_keyframe(gray)
        else:
            # --- frame-to-frame (en iyi sonuç) ---
            res = self._vo_step(gray)
            if res is not None and res[0] is not None and self.scale.d is not None:
                R_rel, t_od, n = res
                self.n_denied.append(n.copy())
                pos_before = self.accum.position()
                self.accum.integrate(R_rel, self._R_tilt @ self.scale.to_metric(t_od, n))
                self._vel_hist.append(self.accum.position() - pos_before)
                self._bridge_run = 0

                # Periyodik atlamalı-düzeltme
                sc = self.cfg.skip_correction
                if sc.enabled:
                    if len(self._skip_hist) >= sc.every:
                        self._skip_correction(gray)
                        self._skip_hist = []
                    self._skip_hist.append((gray, self.accum.R.copy(),
                                            self.accum.t.copy()))
            else:
                self.tracking_loss_count += 1
                self.loss_frames.append(idx)
                self._skip_hist = []   # zincir koptu, pencereyi sıfırla
                self._bridge_loss()

        self.prev_gray = gray
        self._prev_health = 0
        p_world = self.aligner.apply(self.accum.position())
        return PositionEstimate(fid, p_world)


def build_estimator(cfg=CFG):
    """config.estimator seçimine göre estimator üretir."""
    return BaselineEstimator(cfg) if cfg.estimator == "baseline" else PositionEstimator(cfg)
