# TEKNOFEST 2026 Havacılıkta Yapay Zeka Yarışması

TEKNOFEST 2026 Havacılıkta Yapay Zeka Yarışması için geliştirdiğimiz sistem. Üç görev de resmi Takım Bağlantı Arayüzü'ne bağlı; `main.py` değerlendirme sunucusundan kareleri çekip her kare için üç görevin çıktısını tek tahmin olarak gönderiyor.

| Görev | Ne yapıyor | Yöntem |
|---|---|---|
| Görev 1 | Nesne tespiti (Taşıt, İnsan, UAP, UAİ) + taşıt hareket durumu + iniş alanı uygunluğu | YOLO, isteğe bağlı SAHI, ByteTrack, ego-motion telafisi |
| Görev 2 | GPS kesildiğinde hava aracının konum kestirimi | Homografi tabanlı görsel odometri, irtifa ile ölçek, Umeyama kalibrasyonu, yeniden çapalama |
| Görev 3 | Verilen referans nesneyi karelerde bulma (zero-shot) | DINOv3 ViT-L/16 yama özellikleri + FAISS benzerlik araması, MobileSAM ile kutu iyileştirme |

## Klasör yapısı

```
├── TAKIM_BAGLANTI_ARAYUZU/     resmi arayüz; main.py buradan çalışır, modeller src/object_detection_model.py'de bağlı
│   └── config/example.env      .env şablonu
├── gorevler/
│   ├── gorev_1/                nesne tespiti paketi (task1/), testler, ayrıntılı README
│   ├── gorev_2/                pozisyon kestirimi (pipeline/, estimator.py, arayüz adaptörü)
│   └── gorev_3/                referans nesne tespiti (src/, run_detection.py, Streamlit demo app.py)
├── dogrulama/mock_server.py    yarışma sunucusunu taklit eden yerel sahte sunucu (prova için)
├── yerel_replay_server.py      kayıtlı bir oturumu sunucusuz yeniden oynatır
├── gorev1_degerlendirme.py     Görev 1 için mAP@0.5, sınıf bazında P/R/F1 ve kare süresi
├── gorev3_sure_testi.py        Görev 3 kare başı süre ölçümü (DINOv3 / SAM ayrı ayrı)
├── modelleri_uygula.py         modelleri test karelerine uygulayıp çıktıları çizer
├── sahi_ab_test.py             Görev 1'de SAHI açık/kapalı karşılaştırması
└── KURULUM_NOTU.md             kurulum, çalıştırma, prova ve sorun giderme adımları
```

## Model ağırlıkları

Ağırlıklar boyutları yüzünden repoya konmadı. Çalıştırmadan önce aşağıdaki yerlere koyulması gerekiyor:

| Dosya | Konacağı yer | Kaynak |
|---|---|---|
| `gorev_1_yolo.pt` (~158 MB) | `gorevler/gorev_1/` (alternatif: `gorevler/gorev_1/weights/best.pt`) | Takımın eğittiği YOLO modeli, ekipten alınır |
| `model.safetensors` (~1.2 GB) | `gorevler/gorev_3/dinov3_vits16_3/` | [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) (Hugging Face'te lisans onayı istiyor) |
| `mobile_sam.pt` (~40 MB) | `gorevler/gorev_3/` | Ultralytics MobileSAM ağırlığı |

Not: `dinov3_vits16_3` klasör adı eski denemelerden kaldı, içindeki model ViT-L/16. Klasördeki `config.json` ve `preprocessor_config.json` repoda var, sadece `model.safetensors` eklenmeli.

Görev 3 ağırlığı bulamazsa kendini devre dışı bırakır, Görev 1 ve Görev 2 çalışmaya devam eder.

## Hızlı başlangıç

```bash
python -m venv venv
venv\Scripts\activate            # Windows

pip install -r TAKIM_BAGLANTI_ARAYUZU/requirements.txt
pip install -r gorevler/gorev_1/requirements.txt
pip install -r gorevler/gorev_2/requirements.txt
pip install -r gorevler/gorev_3/requirements.txt

copy TAKIM_BAGLANTI_ARAYUZU\config\example.env TAKIM_BAGLANTI_ARAYUZU\config\.env
# .env içine takım adı, şifre ve sunucu adresini yaz

cd TAKIM_BAGLANTI_ARAYUZU
python main.py
```

Python 3.10–3.12 ile test edildi. Sahte sunucuyla prova, kesinti sonrası devam etme ve sorun giderme için `KURULUM_NOTU.md` dosyasına bak.

## Repoda olmayanlar

Yarışma verileri (örnek oturum kareleri, referans görselleri, Görev 1/2 doğrulama setleri), şartname PDF'leri, sonuç videoları ve `.env` dosyası bilerek dışarıda bırakıldı. Değerlendirme betikleri bu verileri `veri/` ve `test/` klasörlerinde bekliyor.

## İlgili repo

Görev 3'teki DINOv2/DINOv3 referans eşleştirme yaklaşımının geliştirme ve deney sürümü: [hidroksit/dino-zeroshot-reference-detection](https://github.com/hidroksit/dino-zeroshot-reference-detection)
