"""TEKNOFEST resmi TAKIM_BAGLANTI_ARAYUZU adaptörü (Görev 2 - pozisyon kestirimi).

Resmi arayüzün src/object_detection_model.py dosyasındaki detect() içine
minimal dokunuşla entegre edilir; bizim pipeline'a hiç dokunulmaz.

Kullanım (resmi repo tarafında):

    # object_detection_model.py başında:
    from integration.teknofest_adapter import PositionAdapter

    # __init__ içinde:
    self.pos_adapter = PositionAdapter()

    # detect() içinde, Görev 2 bloğu yerine:
    xyz = self.pos_adapter.step(frame_image_path, health_status,
                                prediction.gt_translation_x,
                                prediction.gt_translation_y,
                                prediction.gt_translation_z)
    if xyz is not None:
        prediction.add_translation_object(DetectedTranslation(*xyz))

Notlar:
- health_status resmi arayüzde STRING gelir: '0' / '1' / None.
- health='1' iken GT (gt_x/y/z) mevcuttur; adaptör bunu hem kalibrasyona
  besler hem de aynen geri döndürür (şartname: healthy'de GT göndermek serbest).
- health='0' iken kendi kestirimimiz döner.
- health=None (translation alınamadı) -> None döner, Görev 2 çıktısı üretilmez.
- Warm-up/NaN kestirimlerde None döner (boş detected_translations geçerli).
- Recovery: süreç yeniden başlarsa, daha önce inen kareler recover() ile
  sırayla estimator'dan geçirilip iç durum yeniden kurulur.
"""
import os
import re
import sys
import logging

import numpy as np
import cv2

# Bu dosya resmi repoya kopyalanırsa position_estimation kökünü path'e ekle
_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from config import CFG
from data.session_data import FramePacket
from estimator import PositionEstimator


class PositionAdapter:
    """PositionEstimator'ı resmi arayüzün detect() akışına bağlar."""

    def __init__(self, cfg=CFG):
        self.cfg = cfg
        self.estimator = PositionEstimator(cfg)
        self._index = 0   # işlenen kare sayacı (FramePacket.index)
        self._defense_snapshot = (0, 0, 0, 0, 0)   # savunma sayaçları son durumu

    def _log_defense_counters(self):
        """Savunma hattı sayaçları değiştiyse logla (yarışma logunda iz kalsın)."""
        est = self.estimator
        snap = (est.tracking_loss_count,
                est.decomp.degenerate_count if est.decomp else 0,
                est.dense.low_variance_count,
                est.bridge_count,
                est.calib_warn_count)
        if snap != self._defense_snapshot:
            logging.info(f"[SAVUNMA] kare={self._index} takip_kaybi={snap[0]} "
                         f"dejenere_H={snap[1]} dusuk_akis_var={snap[2]} "
                         f"koprulme={snap[3]} s_uyari={snap[4]}")
            self._defense_snapshot = snap

    # ------------------------------------------------------------------
    @staticmethod
    def _parse_health(health_status) -> int | None:
        """Resmi arayüz health'i string verir: '0'/'1'; None = translation yok."""
        if health_status is None:
            return None
        try:
            return int(health_status)
        except (TypeError, ValueError):
            logging.warning(f"Beklenmeyen health_status: {health_status!r}")
            return None

    @staticmethod
    def _parse_gt(gt_x, gt_y, gt_z) -> np.ndarray | None:
        if gt_x is None or gt_y is None or gt_z is None:
            return None
        try:
            return np.array([float(gt_x), float(gt_y), float(gt_z)], dtype=np.float64)
        except (TypeError, ValueError):
            return None

    # ------------------------------------------------------------------
    def step(self, frame_image_path: str, health_status,
             gt_x=None, gt_y=None, gt_z=None):
        """Bir kareyi işler. (x, y, z) tuple'ı ya da None döndürür.

        None = bu kare için Görev 2 çıktısı gönderme (warm-up, health yok,
        görüntü okunamadı vb.). Boş detected_translations sunucuda geçerlidir.
        """
        health = self._parse_health(health_status)
        gt = self._parse_gt(gt_x, gt_y, gt_z)

        # cv2.imread Windows'ta Türkçe karakterli yollarda sessizce None döner;
        # fromfile+imdecode unicode yollarda da çalışır.
        try:
            raw = np.fromfile(frame_image_path, dtype=np.uint8)
            image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        except (OSError, ValueError):
            image = None
        if image is None:
            logging.error(f"Görüntü okunamadı: {frame_image_path}")
            return None

        if health is None:
            # Translation alınamadı: kareyi yine de estimator'dan geçir ki takip
            # zinciri kopmasın; ama çıktı gönderme. health=1 + ref=None kullanılır:
            # healthy dalı ref'siz kareyi güvenle atlar (kalibrasyon çifti eklemez,
            # _finalize_calibration'ı erken tetiklemez). health=0 gönderilseydi
            # kalibrasyon penceresi içindeki tek bir None karesi kalibrasyonu
            # erken sonlandırırdı.
            packet = FramePacket(index=self._index,
                                 frame_id=os.path.basename(frame_image_path),
                                 image=image, health_status=1, ref_translation=None)
            self.estimator.process(packet)
            self._index += 1
            return None

        packet = FramePacket(index=self._index,
                             frame_id=os.path.basename(frame_image_path),
                             image=image, health_status=health,
                             ref_translation=gt if health == 1 else None)
        estimate = self.estimator.process(packet)
        self._index += 1
        self._log_defense_counters()

        if health == 1:
            # Şartname: healthy'de referansı aynen göndermek serbest (hata sıfır).
            if gt is not None:
                return (float(gt[0]), float(gt[1]), float(gt[2]))
            return None

        # health == 0: kendi kestirimimiz
        t = estimate.translation
        if np.any(np.isnan(t)):
            return None   # warm-up vb.
        return (float(t[0]), float(t[1]), float(t[2]))

    # ------------------------------------------------------------------
    def recover(self, images_folder: str, health_lookup=None):
        """Süreç yeniden başladıysa: daha önce inmiş kareleri sırayla işleyip
        iç durumu yeniden kur.

        images_folder: inen karelerin klasörü (referanslar alt klasörü hariç).
        health_lookup: opsiyonel callable(frame_name) -> (health_status, gt_x, gt_y, gt_z)
            ya da None (bu kare işlenmez — örn. indirilmiş ama henüz
            gönderilmemiş mevcut kare; onu detect() akışı işleyecek).
            Verilmezse kareler health=None gibi (çıktısız, sadece zincir kurma)
            işlenir — kalibrasyon GT gerektirdiğinden health_lookup sağlamak
            kalibrasyon penceresi için önemlidir.
        """
        if not os.path.isdir(images_folder):
            return 0
        num_re = re.compile(r"(\d+)")
        files = sorted(
            (f for f in os.listdir(images_folder)
             if f.lower().endswith((".webp", ".jpg", ".jpeg", ".png"))),
            key=lambda f: int(num_re.search(f).group(1)) if num_re.search(f) else 0,
        )
        n = 0
        for fname in files:
            path = os.path.join(images_folder, fname)
            if health_lookup is not None:
                rec = health_lookup(fname)
                if rec is None:
                    continue   # günlükte yok: bu kare tamamlanmamış, sırası gelince işlenir
                h, gx, gy, gz = rec
                self.step(path, h, gx, gy, gz)
            else:
                self.step(path, None)
            n += 1
        logging.info(f"Recovery: {n} önceki kare yeniden işlendi.")
        return n
