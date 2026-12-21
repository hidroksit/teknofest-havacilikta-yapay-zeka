"""Merkezi konfigürasyon.

Tüm sabitler ve ayarlanabilir parametreler burada toplanır; başka hiçbir
dosyada "sihirli sayı" olmaz. Bir eşiği değiştirmek istediğinde tek yer burası.
"""
from dataclasses import dataclass, field
from typing import Tuple
import numpy as np


# --- Yarışma protokolü (şartname, Görev 2) -------------------------------
FPS = 7.5                  # sunucu kareleri 7.5 fps verir (30fps kaynağın her 4. karesi)
SESSION_FRAMES = 2250      # 5 dk * 7.5 fps (değişebilir)
HEALTHY_FRAMES = 450       # ilk 1 dk: gps_health_status=1 garantili
WARMUP_FRAMES = 10         # ilk kareler değerlendirmeye katılmaz -> NaN gönderilebilir
# Origin = ilk kare, drone merkezi; z ekseni "down". Konum metre cinsinden,
# ilk görüntüye göre yer değiştirme (translation_x/y/z).


@dataclass
class Paths:
    """Offline geliştirme için yerel yollar (yarışmada kullanılmaz)."""
    frames_dir: str = "data/2026_ornek_veri_rgb/frames_rgb_30fps"
    gt_csv: str = "data/2026_ornek_veri_rgb/THYZ_2026_Ornek_Veri_1_translation.csv"
    # Kaynak kare hızı: 2026 örnek veri 30fps (her 4. kare alınır),
    # 2025 oturumları zaten 7.5fps (step=1).
    source_fps: float = 30.0


@dataclass
class CameraIntrinsics:
    """Tek bir kamera/çözünürlük seti için intrinsics."""
    K: np.ndarray            # 3x3, standart OpenCV düzeni [[fx,0,cx],[0,fy,cy],[0,0,1]]
    dist: np.ndarray         # [k1, k2, p1, p2]  (şimdilik saklanır, undistort ayrı adım)
    image_size: Tuple[int, int]  # (genişlik, yükseklik)


def _K(fx, fy, cx, cy) -> np.ndarray:
    return np.array([[fx, 0.0, cx],
                     [0.0, fy, cy],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


# Ölçülen kalibrasyon setleri
INTRINSICS_RGB_1080P = CameraIntrinsics(
    K=_K(fx=1389.7, fy=1387.1, cx=954.0, cy=558.9),
    dist=np.array([0.1378, -0.2564, 0.0, 0.0], dtype=np.float64),
    image_size=(1920, 1080),
)

INTRINSICS_RGB_4K = CameraIntrinsics(
    K=_K(fx=2792.2, fy=2795.2, cx=1988.0, cy=1562.2),
    dist=np.array([0.0798, -0.1867, 0.0, 0.0], dtype=np.float64),
    image_size=(4000, 3000),
)

INTRINSICS_THERMAL = CameraIntrinsics(
    K=_K(fx=731.80, fy=732.02, cx=319.24, cy=251.24),
    dist=np.array([-0.3507, 0.1137, 0.0, 0.0], dtype=np.float64),
    image_size=(640, 512),
)


def get_intrinsics(modality: str, image_shape: tuple) -> CameraIntrinsics:
    """Modalite ve görüntü boyutuna göre doğru intrinsics setini döndürür.

    image_shape: numpy array shape'i (H, W) ya da (H, W, C).
    """
    if modality == "thermal":
        return INTRINSICS_THERMAL
    # RGB: genişliğe bakarak 1080p mi 4K mi ayırt et
    w = image_shape[1]
    return INTRINSICS_RGB_4K if w >= 3000 else INTRINSICS_RGB_1080P


@dataclass
class Camera:
    """Aktif kamera intrinsics'i. get_intrinsics() ile çalışma zamanında güncellenir."""
    # Başlangıç değeri yok; estimator ilk karede set eder.
    # Doğrudan erişim yerine get_intrinsics() kullan.
    pass


@dataclass
class Tracking:
    """Özellik tespiti ve takibi (Shi-Tomasi + Lucas-Kanade)."""
    max_corners: int = 1500
    quality_level: float = 0.01
    min_distance: int = 8
    lk_win_size: int = 21
    lk_max_level: int = 3            # piramidal -> hızlı manevralarda kararlı
    min_tracked_points: int = 40     # bunun altına düşersek yoğun akışa düş


@dataclass
class Homography:
    """findHomography + RANSAC ve ayrıştırma parametreleri."""
    ransac_reproj_threshold: float = 1.5   # A/B: 1.5 kazandı (80.8m < 84.3m @3.0)
    min_inliers: int = 30
    # İkinci-geçiş: RANSAC inlier'larından en kötü %20 reprojection hatalıyı at,
    # H'yi kalanlarla least-squares (method=0) yeniden fit et.
    refine_homography: bool = True
    refine_drop_frac: float = 0.2
    # Yere bakan kamerada düzlem normali ~ optik eksen [0,0,1].
    # Ayrıştırmadaki 4 çözümden normali buna en yakın olan seçilir.
    expected_normal: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))


@dataclass
class Scale:
    """Metrik ölçek (irtifa) kalibrasyonu."""
    # İrtifa kabaca sabit mi? Önce örnek verinin z profiline bakıp karar ver.
    # True  -> d sabit (en dayanıklı, ölçek drift'i ölür)
    # False -> d normal-bileşeniyle propagate edilir
    constant_altitude: bool = True


@dataclass
class Keyframe:
    """Denied fazında frame-to-keyframe eşleme parametreleri."""
    min_inliers: int = 40           # H inlier sayısı bu eşiğin altına düşünce yenile
    max_dist_m: float = 3.0         # keyframe'den bu kadar uzaklaşınca yenile (metre)
    max_frames: int = 25            # bu kadar kare geçince ne olursa olsun yenile


@dataclass
class SkipCorrection:
    """Denied fazında periyodik atlamalı-düzeltme (local BA'nın hafif ön hali).

    Her `every` karede bir, `every` kare önceki kareyle doğrudan H ölçülür;
    zincir pozu doğrudan ölçümle harmanlanır: p = alpha*dogrudan + (1-alpha)*zincir.
    """
    enabled: bool = False     # A/B: 84.279m'ye karşı regresyon verdi (121.8m)
    every: int = 5            # kaç karede bir doğrudan ölçüm
    alpha: float = 0.7        # doğrudan ölçümün ağırlığı
    min_inliers: int = 50     # doğrudan H bu inlier'ın altındaysa atla (zincire dokunma)


@dataclass
class Robustness:
    """Göl (su üstü) testinin gösterdiği savunma hatları.

    Sağlıklı (dokulu) veride bu savunmalar hiç tetiklenmemeli; tetiklenme
    sayaçları run.py sonunda yazdırılır.
    """
    # 1a) Dejenere-H: decompose'un TÜM çözümlerinde ||t/d|| bu eşiğin
    #     altındaysa H sahte-güvenli (≈kimlik) sayılır -> takip kaybı.
    #     Referans: sağlıklı veride tipik ||t/d|| ~ 0.02-0.03.
    degenerate_t_norm: float = 1e-4
    # 1b) Farneback akış alanının varyansı (px^2, iki bileşenin varyans
    #     toplamı) bu eşiğin altındaysa H fit etmeye hiç çalışma -> kayıp.
    min_flow_variance: float = 0.01
    # 2) Sabit-hız köprüleme: takip kaybı karelerinde son bridge_window
    #    sağlam karenin ortalama metrik hızıyla pozu ilerlet (donma yerine).
    bridge_on_loss: bool = True
    bridge_window: int = 5
    # Ardışık köprüleme sınırı: bu kadar kareden uzun kayıplarda ekstrapolasyon
    # sınırsız hata biriktirir (göl testi: 132 karelik kayıpta kaçak) -> donmaya dön.
    bridge_max_frames: int = 15
    # 3) Kalibrasyon sağlığı: Umeyama s bu bandın dışındaysa kalibrasyonu
    #    kilitleme; health=1 sürdükçe çift toplamaya devam et. Health=0'a
    #    geçilmişse eldekiyle (uyarıyla) devam edilir.
    umeyama_s_band: Tuple[float, float] = (0.7, 1.4)


@dataclass
class Modality:
    """RGB / termal ön işleme. İki modalite asla aynı anda gelmez."""
    thermal_clahe_clip: float = 2.0
    thermal_clahe_grid: int = 8
    use_undistort: bool = True   # False yapınca distortion düzeltmesi devre dışı (karşılaştırma için)


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    camera: Camera = field(default_factory=Camera)
    tracking: Tracking = field(default_factory=Tracking)
    homography: Homography = field(default_factory=Homography)
    scale: Scale = field(default_factory=Scale)
    keyframe: Keyframe = field(default_factory=Keyframe)
    skip_correction: SkipCorrection = field(default_factory=SkipCorrection)
    robustness: Robustness = field(default_factory=Robustness)
    modality: Modality = field(default_factory=Modality)

    # Offline testte GPS kesintisini nereden simüle edeceğin (None = HEALTHY_FRAMES sonrası)
    denied_start: int | None = None
    denied_duration: int | None = None   # None = oturum sonuna kadar

    # Toggle modu: denied_start sonrası health 0/1 periyodik geçiş.
    # Örn. toggle_denied=300, toggle_healthy=100 => 300 kare denied, 100 kare healthy, ...
    # İkisi de None ise toggle devre dışı (tek blok denied davranışı).
    toggle_denied: int | None = None
    toggle_healthy: int | None = None

    # Estimator seçimi: "baseline" (ölçüm koşumunu hemen çalıştırmak için) veya "vo"
    estimator: str = "vo"
    # Denied fazında keyframe-to-current mi yoksa frame-to-frame mi kullanılsın?
    use_keyframe: bool = False   # True = kf->curr, False = frame-to-frame (şu an en iyi)

    # Kamera eğikliği düzeltmesi: kalibrasyon penceresindeki ortalama n'i
    # [0,0,1]'e döndüren rotasyonla t_metrik düzeltilir (sistematik z biası hipotezi).
    tilt_correction: bool = False   # A/B: hipotez reddedildi (90.0m > 84.3m)


CFG = Config()
