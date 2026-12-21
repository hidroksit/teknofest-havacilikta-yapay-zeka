import json
import logging
import os
import sys
import time
import random
import requests

from .constants import classes, landing_statuses, moving_statuses
from .detected_object import DetectedObject
from .detected_translation import DetectedTranslation
from .reference_prediction import ReferencePrediction

# Görev modülleri: paket köküne GÖRE göreli çözülür — zip hangi makinede
# hangi klasöre açılırsa açılsın çalışır (mutlak yol YOK).
# Bu dosya: <paket>/TAKIM_BAGLANTI_ARAYUZU/src/object_detection_model.py
from pathlib import Path

_PKG_BASE = Path(__file__).resolve().parents[2]
_GOREV1_MODEL = str(_PKG_BASE / "gorevler" / "gorev_1_yolo.pt")
_GOREV1_ROOT = str(_PKG_BASE / "gorevler" / "gorev_1")   # task1 paketi burada
_GOREV2_ROOT = str(_PKG_BASE / "gorevler" / "gorev_2")
_GOREV3_ROOT = str(_PKG_BASE / "gorevler" / "gorev_3")

# Görev 3 kutu rafine yöntemi: True -> MobileSAM (piksel-hassas segmentasyon),
# False -> DINO tabanlı refine_boxes (pipeline'ın varsayılan/test edilmiş yolu).
# SAM yüklenemez/başarısızsa otomatik refine_boxes'a düşülür (Görev 3 çökmez).
_GOREV3_USE_SAM = True
if _GOREV2_ROOT not in sys.path:
    sys.path.insert(0, _GOREV2_ROOT)
from integration.teknofest_adapter import PositionAdapter


def check_cuda_working():
    """CUDA'nın hem yüklü olduğunu hem de donanımla uyumlu çalıştığını test eder.
    Blackwell (RTX 50-serisi) uyumsuzluklarında doğrudan False dönerek CPU'ya düşmesini sağlar.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        t = torch.tensor([1.0], device="cuda")
        _ = t * 2
        return True
    except Exception:
        return False


# ---------- GÖREV 1 SARMALAYICISI (YOLO Nesne Tespiti) ----------

# Model sınıf indeksleri → yarışma sınıf adları
# {0: 'tasit', 1: 'insan', 2: 'uap', 3: 'uai'}
_GOREV1_CLASS_MAP = {0: "Tasit", 1: "Insan", 2: "UAP", 3: "UAI"}


class Gorev1Detector:
    """gorevler/gorev_1 (task1) — nesne tespiti + iniş/hareket durumu sarmalayıcısı.

    Görev 1 artık kendi kendine yeten `task1` paketiyle geliyor (tek giriş noktası
    Task1Pipeline): YOLO(best.pt) + opsiyonel SAHI + sınıf-bağımsız NMS + collapse
    + ByteTrack/ego-motion hareket durumu + iniş durumu mantığı.

    - Tembel yükleme: pipeline (dolayısıyla YOLO) ilk karede bir kez kurulur.
    - Tam yalıtım: yükleme veya çıkarım başarısızsa Görev 1 kalıcı devre dışı
      kalır; Görev 2 ve 3 akışı ASLA etkilenmez.
    - Durum çıktısı: landing_status (yalnız UAP/UAİ) ve moving_status (yalnız
      Taşıt) task1 tarafından hesaplanır ve DetectedObject'e aynen aktarılır.
    - Kare, Windows'ta Türkçe karakterli yollarda da okunabilsin diye
      np.fromfile+imdecode ile okunur (cv2.imread yerine).
    """

    def __init__(self):
        self._state = "bekliyor"     # bekliyor | hazir | devre_disi
        self._pipeline = None

    def _load(self):
        if _GOREV1_ROOT not in sys.path:
            sys.path.insert(0, _GOREV1_ROOT)
        from task1 import Task1Pipeline
        self._pipeline = Task1Pipeline()   # best.pt/gorev_1_yolo.pt burada bir kez yüklenir
        logging.info("[GOREV1] task1 pipeline yüklendi (Task1Pipeline).")

    @staticmethod
    def _read_bgr(frame_image_path):
        """cv2.imread Windows'ta Türkçe yolda None döner; fromfile+imdecode güvenli."""
        import numpy as np
        import cv2
        raw = np.fromfile(frame_image_path, dtype=np.uint8)
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)

    def detect(self, frame_image_path, image_url="", video_name=""):
        """Tek karede Görev 1: DetectedObject listesi döndürür.
        Hiçbir istisna dışarı sızmaz (Görev 2/3 asla etkilenmez)."""
        if self._state == "devre_disi":
            return []
        if self._state == "bekliyor":
            try:
                t0 = time.perf_counter()
                self._load()
                self._state = "hazir"
                logging.info(f"[GOREV1] model hazır ({time.perf_counter() - t0:.1f}s)")
            except Exception as e:
                self._state = "devre_disi"
                logging.error(f"[GOREV1] yükleme başarısız — Görev 1 devre dışı: {e}")
                return []
        try:
            frame_bgr = self._read_bgr(frame_image_path)
            if frame_bgr is None:
                logging.error(f"[GOREV1] kare okunamadı: {frame_image_path}")
                return []
            dets = self._pipeline.process(
                frame_bgr=frame_bgr,
                image_url=image_url,
                video_name=video_name,
            )
            detections = []
            for d in dets:
                # team_cls TUPLE olmalı: DetectedObject.create_payload int(cls[0])+1 yapar
                detections.append(DetectedObject(
                    cls=(d.team_cls,),
                    landing_status=d.landing_status,
                    moving_status=d.moving_status,
                    top_left_x=d.x1,
                    top_left_y=d.y1,
                    bottom_right_x=d.x2,
                    bottom_right_y=d.y2,
                ))
            if detections:
                logging.info(f"[GOREV1] {len(detections)} nesne tespit edildi.")
            return detections
        except Exception as e:
            logging.error(f"[GOREV1] çıkarım hatası (loglandı, geçiliyor): {e}")
            return []


class Gorev3Detector:
    """gorevler/gorev_3 (DINO + FAISS + SAM referans nesne tespiti) sarmalayıcısı.

    - Tembel yükleme: model ilk aktif referans karesinde yüklenir (ağır import
      ve indirme oturum başını yavaşlatmaz).
    - Tam yalıtım: yükleme başarısızsa Görev 3 kalıcı devre dışı kalır; kare
      başına hatalar loglanır ve None döner — Görev 2 akışı ASLA etkilenmez.
    - Ağırlıklar göreli: gorevler/gorev_3/dinov3_vits16_3/ yerel model klasörü
      (run_detection.py --backbone varsayılanıyla aynı). Hub'a gidilmez.
    - Akış run_detection.main() ile eşitlendi: detect_hybrid -> refine_boxes ->
      suppress_overlaps -> tek tespit. (SAM yeni akışta kullanılmıyor.)
    - Not: gorev_3'ün 'src' paketi arayüzün 'src' paketiyle isim çakışır;
      yükleme penceresinde sys.modules geçici değiştirilip geri alınır.
    """

    def __init__(self):
        self._state = "bekliyor"     # bekliyor | hazir | devre_disi
        self._rd = None              # run_detection modülü (detect_hybrid vb.)
        self._model = None
        self._model_name = ""
        self._device = None
        self._embed = None           # referans embedding fonksiyonu
        self._matchers = {}          # ref_url -> ReferenceMatcher (önbellek)
        self._matcher_cls = None
        self._sam = None             # MobileSAM rafine örneği (opsiyonel)
        self._sam_cls = None         # SamRefiner sınıfı (src.sam'dan)

    def _load(self):
        import importlib
        import torch
        from torchvision import transforms
        from PIL import Image

        saved = {k: v for k, v in sys.modules.items()
                 if k == "src" or k.startswith("src.")}
        for k in saved:
            del sys.modules[k]
        sys.path.insert(0, _GOREV3_ROOT)
        try:
            rd = importlib.import_module("run_detection")
            backbone_mod = importlib.import_module("src.backbone")
            search_mod = importlib.import_module("src.search")
            # SAM importu opsiyonel: başarısızsa kritik importları BOZMAZ.
            try:
                sam_mod = importlib.import_module("src.sam") if _GOREV3_USE_SAM else None
            except Exception:
                sam_mod = None
        finally:
            for k in [k for k in list(sys.modules)
                      if k == "src" or k.startswith("src.")]:
                del sys.modules[k]
            sys.modules.update(saved)
            try:
                sys.path.remove(_GOREV3_ROOT)
            except ValueError:
                pass

        # Yerel model klasörü (run_detection.py --backbone varsayılanı ile aynı).
        backbone_dir = Path(_GOREV3_ROOT) / "dinov3_vits16_3"
        st = backbone_dir / "model.safetensors"
        if not backbone_dir.is_dir():
            raise RuntimeError(f"model klasörü yok: {backbone_dir}")
        if st.exists() and st.stat().st_size < 10_000:
            # git-lfs işaretçisi: gerçek ağırlık çekilmemiş (git lfs pull gerekli)
            raise RuntimeError(
                f"model.safetensors bir git-LFS işaretçisi ({st.stat().st_size} B) — "
                "gerçek ağırlık dosyası pakete konmalı")
        self._model_name = str(backbone_dir)
        self._device = torch.device("cuda" if check_cuda_working() else "cpu")
        if self._device.type == "cpu":
            torch.set_num_threads(os.cpu_count() or 4)
        self._model = backbone_mod.DinoBackbone(self._model_name).to(self._device)
        self._rd = rd
        self._matcher_cls = search_mod.ReferenceMatcher
        self._sam_cls = getattr(sam_mod, "SamRefiner", None) if sam_mod is not None else None

        transform_224 = transforms.Compose([
            transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        model, device = self._model, self._device
        import torch.nn.functional as F

        def embed_reference(ref_img, n_rot=12):
            """run_detection.main() içindeki çok-açılı embedding'in birebir kopyası."""
            variations = [ref_img.rotate(360.0 * k / n_rot, expand=True,
                                         fillcolor=(128, 128, 128)) for k in range(n_rot)]
            variations.append(ref_img.transpose(Image.FLIP_LEFT_RIGHT))
            vecs = []
            for v_img in variations:
                tensor = transform_224(v_img).unsqueeze(0).to(device)
                with torch.inference_mode():
                    vecs.append(F.normalize(model(tensor), p=2, dim=1))
            return torch.cat(vecs, dim=0)

        self._embed = embed_reference

        # MobileSAM rafine (opsiyonel, piksel-hassas kutu): yüklenemezse
        # self._sam = None kalır ve detect() otomatik refine_boxes'a düşer.
        self._sam = None
        if self._sam_cls is not None:
            try:
                sam_weights = str(Path(_GOREV3_ROOT) / "mobile_sam.pt")
                self._sam = self._sam_cls(
                    weights=sam_weights,
                    device="cuda" if check_cuda_working() else "cpu")
                logging.info(f"[GOREV3] MobileSAM rafine AKTIF ({sam_weights}).")
            except Exception as e:
                self._sam = None
                logging.warning(f"[GOREV3] MobileSAM yüklenemedi, DINO refine_boxes'a "
                                f"düşülüyor: {e}")

    def _matcher_for(self, ref_url, ref_path):
        if ref_url in self._matchers:
            return self._matchers[ref_url]
        from PIL import Image
        ref_img = Image.open(ref_path).convert("RGB")
        matcher = self._matcher_cls(dim=self._model.dim)
        matcher.add_reference(self._embed(ref_img), name=Path(ref_path).stem)
        matcher.build()
        self._matchers[ref_url] = matcher
        logging.info(f"[GOREV3] referans bankası kuruldu: {ref_url} ({matcher})")
        return matcher

    def detect(self, ref_url, ref_path, frame_image_path):
        """Tek referansı tek karede ara. (x1,y1,x2,y2) ya da None döndürür.
        Hiçbir istisna dışarı sızmaz."""
        if self._state == "devre_disi":
            return None
        if self._state == "bekliyor":
            try:
                t0 = time.perf_counter()
                self._load()
                self._state = "hazir"
                logging.info(f"[GOREV3] model yüklendi: {self._model_name} "
                             f"({time.perf_counter() - t0:.1f}s, cihaz={self._device})")
            except Exception as e:
                self._state = "devre_disi"
                logging.error(f"[GOREV3] yükleme başarısız — Görev 3 devre dışı, "
                              f"Görev 2 etkilenmez: {e}")
                return None
        try:
            if not ref_path or not os.path.exists(ref_path) \
                    or not frame_image_path or not os.path.exists(frame_image_path):
                logging.warning(f"[GOREV3] eksik dosya (ref={ref_path}); atlandı.")
                return None
            from PIL import Image
            target_img = Image.open(frame_image_path).convert("RGB")
            matcher = self._matcher_for(ref_url, ref_path)
            # Çağrı zinciri run_detection.main() ile aynı; benzerlik eşiği
            # kullanıcı isteğiyle 0.45 -> 0.55 (daha katı eşleşme: daha az
            # yanlış pozitif, ama düşük-benzerlikli gerçek eşleşmeler kaçabilir).
            # (--coarse-thresh 0.22, --sizes 128/224/320, --pad 0.0, --candidates 4).
            detections, elapsed = self._rd.detect_hybrid(
                target_img, matcher, self._model, self._device,
                threshold=0.55, coarse_thresh=0.22,
                win_sizes=[128, 224, 320], pad_percent=0.0,
                max_candidates=4)
            # Kutu rafine: MobileSAM (piksel-hassas) varsa onu kullan, yoksa
            # DINO tabanlı refine_boxes'a düş. SAM içi hataları tespit bazında
            # yutar ve orijinal kutuyu döndürür (asla büyütmez).
            if self._sam is not None:
                detections = self._sam.refine(target_img, detections)
            else:
                detections = self._rd.refine_boxes(
                    target_img, detections, matcher, self._model, self._device)
            detections = self._rd.suppress_overlaps(detections)
            if not detections:
                logging.info(f"[GOREV3] eşleşme yok (süre {elapsed:.1f}s).")
                return None
            d = detections[0]   # kare başına tek tespit (run_detection ile aynı)
            logging.info(f"[GOREV3] tespit: ({d['x1']},{d['y1']})-({d['x2']},{d['y2']}) "
                         f"skor={d['score']:.3f} süre={elapsed:.1f}s")
            return (float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"]))
        except Exception as e:
            logging.error(f"[GOREV3] kare tespiti hatası (loglandı, geçiliyor): {e}")
            return None


class ObjectDetectionModel:
    # Base class for team models

    def __init__(self, evaluation_server_url):
        logging.info('Created Object Detection Model')
        self.evaulation_server = evaluation_server_url
        # Görev 1: YOLO nesne tespiti sarmalayıcısı (tembel yükleme)
        self.gorev1 = Gorev1Detector()
        self.pos_adapter = PositionAdapter()
        # Görev 3: tembel yüklenen referans nesne tespit sarmalayıcısı
        self.gorev3 = Gorev3Detector()
        # Kesinti-devam: işlenen her karenin health/GT'si bir günlüğe yazılır;
        # süreç yeniden başlarsa günlükteki kareler recover() ile yeniden işlenir.
        self._recovery_checked = False
        self._trans_log_path = None

    # --- Görev 2 kesinti-devam yardımcıları -------------------------------
    def _ensure_recovery(self, images_folder):
        """İlk karede: önceki koşumdan kalan günlük varsa iç durumu yeniden kur."""
        if self._recovery_checked:
            return
        self._recovery_checked = True
        self._trans_log_path = os.path.join(images_folder, "translations_log.jsonl")
        if not os.path.exists(self._trans_log_path):
            return
        entries = {}
        with open(self._trans_log_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                e = json.loads(line)
                entries[e["image"]] = (e["health"], e["x"], e["y"], e["z"])
        if entries:
            logging.info(f"Recovery başlıyor: günlükte {len(entries)} kare var.")
            self.pos_adapter.recover(images_folder, lambda fn: entries.get(fn))

    def _log_translation(self, image_name, health_status, gt_x, gt_y, gt_z):
        if self._trans_log_path is None:
            return
        with open(self._trans_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"image": image_name, "health": health_status,
                                "x": gt_x, "y": gt_y, "z": gt_z}) + "\n")

    @staticmethod
    def download_image(img_url, images_folder, images_files, retries=3, initial_wait_time=0.1, auth_token=None):
        t1 = time.perf_counter()
        wait_time = initial_wait_time
        # Indirmek istedigimiz frame frames.json dosyasinda mevcut mu kontrol edelim
        image_name = img_url.split("/")[-1]
        # Eger indirecegimiz frame'i daha once indirmediysek indirme islemine gecelim
        if image_name not in images_files:
            headers = {'Authorization': f'Token {auth_token}'} if auth_token else {}
            for attempt in range(retries):
                    try:
                        response = requests.get(img_url, headers=headers, timeout=60)
                        response.raise_for_status()
                        
                        img_bytes = response.content
                        with open(images_folder + image_name, 'wb') as img_file:
                            img_file.write(img_bytes)

                        t2 = time.perf_counter()
                        logging.info(f'{img_url} - Download Finished in {t2 - t1} seconds to {images_folder + image_name}')
                        return

                    except requests.exceptions.RequestException as e:
                        logging.error(f"Download failed for {img_url} on attempt {attempt + 1}: {e}")
                        logging.info(f"Retrying in {wait_time} seconds...")
                        time.sleep(wait_time)
                        wait_time *= 2

            logging.error(f"Failed to download image from {img_url} after {retries} attempts.")
        # Eger indirecegimiz frame'i daha once indirdiysek indirme yapmadan devam edebiliriz
        else:
            logging.info(f'{image_name} already exists in {images_folder}, skipping download.')

    def process(self, prediction, evaluation_server_url, health_status, images_folder, images_files,
                active_refs=None, ref_image_paths=None, auth_token=None):
        # Yarışmacılar resim indirme, pre ve post process vb işlemlerini burada gerçekleştirebilir.
        # Görev 2 kesinti-devam: ilk karede önceki koşumun günlüğünü kontrol et
        # (mevcut kare indirilmeden ÖNCE; recover yalnız günlükteki kareleri işler).
        self._ensure_recovery(images_folder)
        # Download image (Ornek)
        self.download_image(evaluation_server_url + "media" + prediction.image_url, images_folder, images_files, auth_token=auth_token)
        # Örnek: Burada OpenCV gibi bir tool ile preprocessing işlemi yapılabilir. (Tercihe Bağlı)
        # ...
        # Nesne tespiti (Gorev 1), pozisyon kestirim (Gorev 2) ve referans nesne tespiti (Gorev 3)
        # modellerinin tumu self.detect() icinde sira ile calistirilir.
        frame_image_path = images_folder + prediction.image_url.split("/")[-1]
        frame_results = self.detect(prediction, health_status,
                                    active_refs=active_refs or [],
                                    ref_image_paths=ref_image_paths or {},
                                    frame_image_path=frame_image_path)
        # Görev 2 kesinti-devam günlüğü: bu kare işlendi, health/GT'sini kaydet.
        self._log_translation(prediction.image_url.split("/")[-1], health_status,
                              prediction.gt_translation_x,
                              prediction.gt_translation_y,
                              prediction.gt_translation_z)
        # Tahminler objesi FramePrediction sınıfında return olarak dönülmelidir.
        return frame_results

    def detect(self, prediction, health_status, active_refs=None, ref_image_paths=None, frame_image_path=None):
        # --- Görev 1 (Nesne Tespiti + iniş/hareket durumu) ---
        # task1 pipeline ile nesne tespiti. image_url + video_name geçilir:
        # hareket durumu tracker'ı oturum sürekliliği ve tekrar-kare tespiti için
        # bunlara ihtiyaç duyar (video_name değişince motion state sıfırlanır).
        gorev1_detections = self.gorev1.detect(
            frame_image_path, prediction.image_url, prediction.video_name)
        for det in gorev1_detections:
            prediction.add_detected_object(det)

        # Health Status biti hava aracinin uydu haberlesmesinin saglikli olup olmadigini gosterir.
        # Health Status 0 ise sistem calismali 1 ise gelen verinin aynisini gonderilebilir.
        # Görev 2: pozisyon kestirimi adaptörü. health='1' -> GT aynen döner (hata sıfır),
        # health='0' -> homografi-VO kestirimi, None -> çıktı üretilmez (boş liste geçerli).
        xyz = self.pos_adapter.step(frame_image_path, health_status,
                                    prediction.gt_translation_x,
                                    prediction.gt_translation_y,
                                    prediction.gt_translation_z)
        if xyz is not None:
            prediction.add_translation_object(DetectedTranslation(*xyz))

        # --- Gorev 3 (Referans Nesne Tespiti) ---
        # Gorev 1 ve Gorev 2'den sonra, ayni kare icin aktif olan her referans nesnesi
        # uzerinde sira ile calisir. `active_refs` ana donguden gelen pencere-ici aktif
        # referanslari tutar. Aralik disindaki kareler icin buraya hic aktif referans
        # iletilmez; dolayisi ile bu blok hicbir sey eklemez.
        for ref in (active_refs or []):
            start_img = ref.get('frame_start_image_url', '')
            end_img = ref.get('frame_end_image_url', '')
            if not (start_img and end_img and start_img <= prediction.image_url <= end_img):
                continue

            # Gorev 3 model cagrisi — kendi try/except'inde: hata olursa loglanir
            # ve bu referans atlanir; Gorev 2 ciktisi ASLA etkilenmez.
            try:
                ref_path = (ref_image_paths or {}).get(ref.get('url'))
                bbox = self.gorev3.detect(ref.get('url'), ref_path, frame_image_path)
                if not bbox:
                    continue
                prediction.add_reference_prediction(
                    ReferencePrediction(ref['url'], prediction.frame_url, *bbox)
                )
            except Exception as e:
                logging.error(f"[GOREV3] blok hatası (ref={ref.get('url')}): {e} "
                              f"— kare Görev 2 çıktısıyla devam ediyor.")

        return prediction
