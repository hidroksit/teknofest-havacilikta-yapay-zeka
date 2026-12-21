"""Hareket (motion) katmani: ByteTrack + ego-motion (maskeli homografi) telafisi.

SARTNAME UYUMU -- iki AYRI rol, karistirilmamali:

  1) TRACKING + HAREKET KARARI  ->  YALNIZ TASIT.
     ByteTrack'e ve hareketli/sabit kararina sadece taşit kutulari girer;
     moving_status yalnizca taşit Detection'larina yazilir. Insan/UAP/UAI
     ASLA track edilmez, ASLA hareket etiketi almaz.

  2) EGO-MOTION HOMOGRAFI MASKESI  ->  taşit + insan (config.MOTION_MASK_CLASSES).
     Kameranin kendi hareketini arka plan ozelliklerinden kestirirken, kendisi
     hareket eden nesnelerin pikselleri bu kestirimi bozar (yuruyerek hareket eden
     insan 'arka plan' sanilirsa kameranin ne kadar kaydigi yanlis olcuulur, o da
     TUM taşitlarin hareket kararini bozar). Bu yuzden taşit VE insan, ozellik
     cikariminda MASKELENIR. UAP/UAI sabit yer ozelligi oldugu icin maskelenmez.
     -> Bu, tracking degil; sadece homografiyi temiz tutan bir maske.

Tracker state pipeline'da (self) yasar -> kareler arasi sureklilik. VehicleMotionTracker
bir kez kurulur, tum oturum boyunca yasar; oturum (video_name) degisince ic state sifirlanir.
"""
import logging
from . import config


class Tracker:
    def __init__(self):
        self._mt = None
        self._mt_failed = False

    def _ensure_backend(self):
        if self._mt is not None or self._mt_failed:
            return
        try:
            from .vehicle_motion_tracker import VehicleMotionTracker
            self._mt = VehicleMotionTracker(
                fps=config.MOTION_FPS,
                track_activation_threshold=config.MOTION_TRACK_ACT_THRES,
                lost_track_buffer=config.MOTION_LOST_BUFFER,
                minimum_matching_threshold=config.MOTION_MIN_MATCH_THRES,
                homography_max_dimension=config.MOTION_HOMO_MAX_DIM,
                homography_max_features=config.MOTION_HOMO_MAX_FEAT,
                motion_window=config.MOTION_WINDOW,
                minimum_motion_samples=config.MOTION_MIN_SAMPLES,
                move_on_threshold=config.MOTION_MOVE_ON,
                move_off_threshold=config.MOTION_MOVE_OFF,
                fast_move_threshold=config.MOTION_FAST_MOVE,
            )
            logging.info("VehicleMotionTracker hazir.")
        except Exception as e:
            self._mt_failed = True
            logging.warning("VehicleMotionTracker kurulamadi (%s); motion passthrough "
                            "(tum taşitlar Sabit).", e)

    def update(self, dets, ctx):
        if not config.ENABLE_TRACKING:
            return dets
        self._ensure_backend()
        if self._mt is None:
            return dets
        frame_bgr = ctx.image
        if frame_bgr is None:
            logging.warning("Kare okunamadi (%s); motion passthrough.", ctx.image_path)
            return dets

        import numpy as np

        # (2) Homografi maskesi: taşit + insan (config.MOTION_MASK_CLASSES).
        mask_boxes = np.asarray(
            [[d.x1, d.y1, d.x2, d.y2] for d in dets
             if d.team_cls in config.MOTION_MASK_CLASSES],
            dtype=np.float32).reshape(-1, 4)

        # (1) Tracking + hareket: YALNIZ taşit.
        vehicle_dets = [d for d in dets if d.team_cls == config.TASIT]
        if not vehicle_dets:
            # taşit yoksa bile tracker'i ilerlet (homografi referansi + session guncel kalsin)
            try:
                self._mt.update(
                    frame_bgr=frame_bgr,
                    vehicle_boxes=np.empty((0, 4), dtype=np.float32),
                    vehicle_confidences=np.empty((0,), dtype=np.float32),
                    dynamic_mask_boxes=mask_boxes,
                    session_id=getattr(ctx, "video_name", "") or "",
                    frame_key=ctx.image_url or "",
                )
            except Exception as e:
                logging.warning("Motion update hatasi (taşitsiz kare): %s", e)
            return dets

        vehicle_boxes = np.asarray(
            [[d.x1, d.y1, d.x2, d.y2] for d in vehicle_dets], dtype=np.float32).reshape(-1, 4)
        vehicle_conf = np.asarray(
            [d.score for d in vehicle_dets], dtype=np.float32).reshape(-1)

        try:
            results = self._mt.update(
                frame_bgr=frame_bgr,
                vehicle_boxes=vehicle_boxes,
                vehicle_confidences=vehicle_conf,
                dynamic_mask_boxes=mask_boxes,
                session_id=getattr(ctx, "video_name", "") or "",
                frame_key=ctx.image_url or "",
            )
        except Exception as e:
            logging.warning("Motion update hatasi: %s; bu kare taşitlar Sabit.", e)
            return dets

        # Sonuclar vehicle_boxes ile AYNI sirada -> yalniz taşit Detection'larina yaz.
        for d, r in zip(vehicle_dets, results):
            d.moving_status = "1" if r.moving else "0"
            if r.track_id is not None:
                d.track_id = int(r.track_id)
        return dets
