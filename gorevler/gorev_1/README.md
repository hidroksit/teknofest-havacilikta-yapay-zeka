# Görev 1 — Nesne Tespiti (object-detection branch)

TEKNOFEST Havacılıkta Yapay Zeka 2026. Bu branch **yalnızca Görev 1**'i içerir:
tespit (best.pt) + SAHI + hareket (ByteTrack + ego-motion) + inilebilirlik.
task2/task3 ve yarışma arayüzü dosyaları **burada değildir** — birleştiren kişi
her branch'i alıp resmi arayüze takar.

## Ne verir (dış çıktı)

Tek giriş noktası `task1.Task1Pipeline`. Her kare için `Detection` listesi döndürür:

| alan | anlam |
|---|---|
| `team_cls` | 0=Taşıt, 1=İnsan, 2=UAP, 3=UAI (arayüze verilirken +1 kaydırılır) |
| `class_name` | "Tasit"/"Insan"/"UAP"/"UAI" |
| `x1,y1,x2,y2` | orijinal kare pikselinde kutu (xyxy) |
| `landing_status` | "1" inilebilir · "0" inilemez · "-1" iniş alanı değil (yalnız UAP/UAI 1/0) |
| `moving_status` | "1" hareketli · "0" sabit · "-1" taşıt değil (yalnız Taşıt 1/0) |
| `track_id` | ByteTrack kimliği (yalnız taşıt; yoksa -1) |
| `score` | dedektör güveni |

## Kurulum

```bash
pip install -r requirements.txt
# best.pt -> weights/best.pt  (git'e girmez; Drive ile paylaşılır)
# config.py DEVICE=0 (GPU, yarışma).  GPU yoksa "cpu".
```

## Entegrasyon (birleştiren kişi)

Detay: `integration_example.py`. Özet — arayüzün `object_detection_model.py`'sinde:

```python
from task1 import Task1Pipeline

# __init__ (BIR KEZ):
self.task1 = Task1Pipeline()      # best.pt burada yüklenir

# detect() içinde:
dets = self.task1.process(
    frame_bgr=cv2.imread(frame_image_path),
    image_url=prediction.image_url,
    video_name=prediction.video_name,
)
for d in dets:
    prediction.add_detected_object(DetectedObject(
        (d.team_cls,), d.landing_status, d.moving_status, d.x1, d.y1, d.x2, d.y2))
```

Task1Pipeline **bir kez** kurulmalı ve tüm oturum boyunca yaşamalı: tracker ve
ego-motion state'i bu örnek üzerinde tutulur, kareler arası süreklilik böyle sağlanır.

---

## Sistem baştan sona nasıl çalışır

Bir kare geldiğinde `Task1Pipeline.process()` şu sırayı işletir:

### 1. Tespit — `detector.py`
best.pt (YOLO) kareyi `imgsz=1536`'da işler ve ham kutular üretir. Model sınıf id'leri
`MODEL_CLS_MAP` ile team_cls'e maplenir (best.pt zaten `{0:tasit,1:insan,2:uap,3:uai}`,
yani birebir; identity). İsteğe bağlı olarak `config.USE_SAHI=True` ise küçük nesneler
(uzak insanlar) için tiling'li çıkarım açılır — hız bütçesi (~2.4 sn/kare) elverirse.
Çıktı: `RawDet` listesi.

**Neden imgsz=1536:** yarışma kareleri 1080p; insanların çoğu 16–32px. imgsz=640,
24px insanı ~8px'e indirir ve kaybettirir. Native'e yakın çözünürlük en ucuz kaldıraç.

### 2. Sınıf-bağımsız NMS — `postprocess.py`
Collapse'tan **önce** sınıf-bağımsız NMS uygulanır. Alt sınıflar (örn. car/truck/bus)
üst üste kutular üretirse, collapse sonrası bunlar aynı "Taşıt" olur ve çift-kutu cezası
yenirdi. Önce NMS, sonra collapse bunu önler. Çıktı: `Detection` listesi.

### 3. Hareket — `tracking.py` + `vehicle_motion_tracker.py`
Burada **iki ayrı rol var, karıştırılmamalı:**

**(a) Tracking + hareket kararı → YALNIZ TAŞIT.**
Yalnız taşıt kutuları ByteTrack'e girer. Her taşıt bir `track_id` alır, kareler arası
takip edilir. Hareket kararı: taşıtın merkezi, kameranın kendi hareketi telafi edildikten
sonra ne kadar kaydı? İnsan/UAP/UAI **asla** track edilmez, **asla** hareket etiketi almaz.
`moving_status` yalnızca taşıt Detection'larına yazılır.

**(b) Ego-motion homografi maskesi → taşıt + insan.**
Kamera (dron) kendisi hareket ettiği için, iki kare arası her nesne "kaymış" görünür.
Gerçek hareketi ölçmek için önce kameranın ne kadar kaydığını çıkarmak gerekir: arka plan
özelliklerinden (SIFT/ORB) iki kare arası homografi hesaplanır. Ama kendisi hareket eden
nesnelerin (taşıt **ve** insan) pikselleri bu hesabı bozar — yürüyen bir insan "arka plan"
sanılırsa kameranın kayması yanlış çıkar, o da **tüm taşıtların** hareket kararını bozar.
Bu yüzden taşıt ve insan kutuları, özellik çıkarımında **maskelenir** (dışlanır).
UAP/UAI maskelenmez çünkü sabit yer özelliğidir — tam da güvenmek istediğimiz arka plan.

> Özet: insan kutusu **hareket kararına girmez**; yalnızca kameranın kendi hareketini
> temiz ölçmek için bir maskedir. Çıktı sözleşmesi açısından tracker **yalnız taşıt** için
> çalışır. Bu davranış `config.MOTION_MASK_CLASSES` ile kontrol edilir.

Kamera hareketi telafi edildikten sonra taşıtın artık (residual) kayması kutu köşegenine
göre normalize edilir, `motion_window` kare üzerinden medyanı alınır ve histerezisli eşikle
(`MOVE_ON`/`MOVE_OFF`) hareketli/sabit'e karar verilir. Güçlü tek-kare sıçraması
(`FAST_MOVE`) yeni hareketlenen taşıtı erken yakalar. Homografi kalitesi düşükse (yetersiz
eşleşme, kötü açı) o kare örneklenmez, önceki durum korunur.

### 4. İniş + durum sonlandırma — `logic.py`
Önce sınıf başına geçerli aralık sabitlenir (Taşıt: moving 0/1 landing -1; İnsan: -1/-1;
UAP/UAI: moving -1, landing aşağıda). Tracker'ın yazdığı `moving_status` **ezilmez** —
yalnız hiç yazılmamış taşıt varsayılan "0" (Sabit) olur.

Sonra iniş kuralı (şartname, iki katman):
1. **Kenar:** UAP/UAI alanının **tamamı** karede mi? Değilse → inilemez ("0").
2. **Doluluk:** alanın üzerinde tespit edilmiş taşıt/insan kutusuyla **herhangi bir
   çakışma** var mı? Varsa → inilemez ("0").

İkisi de yoksa → inilebilir ("1"). Doluluk = saf bbox-çakışması (any-overlap); bu, temiz
GT üzerinde ölçülerek seçildi (%80.7 doğruluk, sadece-kenar %59'a karşı).

---

## Kritik gerçekler / tuzaklar

- **Task1Pipeline bir kez kurulur.** Her kare `process()` çağrılır. State örnekte yaşar.
- **video_name şart:** oturum değişince motion state'i sıfırlar. Verilmezse ByteTrack ve
  homografi eski oturumun geçmişini taşır.
- **Tekrar-kare güvenli:** aynı `image_url` tekrar gelirse (sunucu reddi sonrası) motion
  önceki sonucu cache'ler, ByteTrack iki kez ilerlemez.
- **Motion eşikleri PROVISIONAL** (`MOVE_ON`/`MOVE_OFF`/`FAST_MOVE`). Etiketli hareketli
  aralıklarla kalibre edilmeli; **final değerlendirme kareleri üzerinde ayarlanmamalı.**
- **Doluluk gürültü guard'ı** (`LANDING_MIN_OVERLAP_PX2`): temiz GT'de 0. best.pt kutuları
  gürültülü olduğundan, sahte küçük tespit pisti yanlış "dolu" yapmasın diye >0 kalibre
  edilebilir.
- **Yarışma GPU'da:** `config.DEVICE = 0`. (Testte cpu'ya çevirdiysen geri al.)

## Testler

```bash
python tests/test_landing.py         # iniş kuralı birim testi (8/8)
python tests/test_motion_wiring.py   # yalnız taşıt track edilir; hareketli→1 sabit→0 insan→-1
python tests/smoke_e2e.py            # gerçek best.pt ile uçtan uca (GPU yoksa DEVICE=cpu)
```

## Dosya haritası

```
task1/
├── __init__.py          # Task1Pipeline, Detection'i disa acar
├── pipeline.py          # GIRIS NOKTASI: Task1Pipeline
├── config.py            # tek ayar noktasi (esikler, sinif haritasi, kamera)
├── schema.py            # RawDet (ic) + Detection (dis cikti)
├── frame_context.py     # kareyi paylasan baglam (dizi ya da yol)
├── detector.py          # YOLO best.pt + opsiyonel SAHI
├── postprocess.py       # sinif-bagimsiz NMS + collapse
├── tracking.py          # ByteTrack + ego-motion sarmalayici (yalniz taşit)
├── vehicle_motion_tracker.py   # motion cekirdegi (SIFT/ORB homografi + ByteTrack)
└── logic.py             # inis kurali + status sonlandirma
integration_example.py   # birlestiriciye: object_detection_model.py'ye nasil takilir
tests/                   # landing / motion / e2e
weights/                 # best.pt buraya (git'e girmez)
```
