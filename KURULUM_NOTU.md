# Kurulum Notu — Çevrimiçi Yarışma Simülasyon Paketi

Repo HERHANGİ bir klasöre klonlanabilir; içindeki tüm yollar görelidir.
Model ağırlıkları repoda yok; nereye konacakları ana README'de yazıyor.
Klasör yapısı (bozma):

```
<paket>/
├── KURULUM_NOTU.md              ← bu dosya
├── TAKIM_BAGLANTI_ARAYUZU/      ← resmi arayüz (modeller bağlı, main.py buradan çalışır)
├── dogrulama/                   ← yerel sahte sunucu (bölüm 6'daki zorunlu test)
└── gorevler/
    ├── gorev_1/                 ← nesne tespiti (YOLO + ByteTrack + iniş/hareket)
    ├── gorev_2/                 ← pozisyon kestirimi (homografi-VO)
    └── gorev_3/                 ← referans nesne tespiti (DINOv3 + FAISS, yerel ağırlık)
```

## 1. Python

**Python 3.10–3.12** kurulu olmalı (3.11 ve 3.12 ile test edildi). Kontrol:
`python --version`

## 2. Sanal ortam + requirements kurulumu

Paket klasöründe bir terminal aç:

```bash
python -m venv venv
venv\Scripts\activate                  # Windows

pip install -r TAKIM_BAGLANTI_ARAYUZU/requirements.txt
pip install -r gorevler/gorev_1/requirements.txt
pip install -r gorevler/gorev_2/requirements.txt
pip install -r gorevler/gorev_3/requirements.txt   # torch dahil, ~2-3 GB, sabır
```

Doğrulanmış sürümler: numpy 2.4.6, opencv 5.0.0.93, torch 2.x (CPU yeterli).

## 3. .env kontrolü → TAKIM_BAGLANTI_ARAYUZU/config/.env

`config/example.env` dosyasını `config/.env` adıyla kopyala ve doldur (`.env` git'e girmez):
- `TEAM_NAME` ve `PASSWORD`: Teknofest'in verdiği takım bilgileri
- `EVALUATION_SERVER_URL`: yarışma günü paylaşılan adres (**sonunda `/` olmalı**)

> DİKKAT: Sunucu her kareye YALNIZCA BİR tahmin kabul eder. Gerçek (puanlanan)
> oturumda `main.py`'yi ancak her şey hazırken çalıştır.

## 4. Çalıştırma

```bash
cd TAKIM_BAGLANTI_ARAYUZU
python main.py
```

### Beklenen ekran çıktısı

```
Started...
Session: <oturum_adı> — resuming from frame 1 of 2250
Frames:   1%|▏         | 23/2250 [00:11<18:04, 2.05it/s]
```

- İlerleme çubuğu kare kare artar (~0.3–0.5 s/kare normaldir).
- İlk ~1 dk (450 kare) GPS sağlıklı: GT aynen gönderilir.
- `[CALIB] d0=...  Umeyama s=...` satırı kalibrasyonun bittiğini gösterir
  (s değeri 0.7–1.4 bandında olmalı; değilse `[CALIB UYARI]` düşer).
- Görev 3 referans penceresine girildiğinde ilk karede model YEREL klasörden
  yüklenir (`gorevler/gorev_3/dinov3_vits16_3/` — internet gerekmez); `_logs/`
  içinde `[GOREV3]` satırları oluşur. Görev 3 hata verirse loglanır ve atlanır —
  Görev 2 çıktısı etkilenmez.
  **ÖNEMLİ:** `dinov3_vits16_3/model.safetensors` ~1.2 GB olmalı. Birkaç yüz
  BAYT ise o bir git-LFS işaretçisidir — gerçek ağırlık dosyasını modelin
  sahibinden alıp üzerine yaz (yoksa Görev 3 kendini devre dışı bırakır,
  Görev 2 normal çalışır).
- Tüm işlem kaydı `TAKIM_BAGLANTI_ARAYUZU/_logs/<takım>_<tarih>.log` dosyasında.

## 5. Kesinti olursa (elektrik, ağ, çökme)

**Sadece tekrar `python main.py` çalıştır.** Arayüz kaldığı kareden devam eder;
bizim taraf da `_images/<oturum>/translations_log.jsonl` günlüğünden iç durumu
otomatik yeniden kurar (logda "Recovery başlıyor: günlükte N kare var" görürsün;
N kareyi yeniden işlemesi birkaç dakika sürer, sonra normal akış devam eder).
`_images/` klasörünü SİLME — kesinti-devam bu klasöre dayanır.

## 6. DOĞRULAMA KOŞUMU (zorunlu, kurulumu yaptığın gün)

Gerçek oturuma girmeden önce paketin SENİN makinende çalıştığını kanıtla.
Yerel sahte sunucu pakette hazır: `dogrulama/mock_server.py`.

### Hazırlık (bir kez)
1. 2026 RGB örnek setini (ekip diskinden) şuraya kopyala:
   ```
   dogrulama/veri/frames_rgb_30fps/                       (30fps PNG kareler)
   dogrulama/veri/THYZ_2026_Ornek_Veri_1_translation.csv
   ```
2. `.env`'i YEDEKLE ve mock'a çevir:
   ```bash
   cd TAKIM_BAGLANTI_ARAYUZU/config
   copy .env .env.gercek
   ```
   `.env` içinde SADECE şu satırı değiştir:
   `EVALUATION_SERVER_URL="http://127.0.0.1:8099/"`

### Koşum
```bash
# Terminal 1 (paket kökünde, venv aktif):
python dogrulama/mock_server.py

# Terminal 2:
cd TAKIM_BAGLANTI_ARAYUZU
python main.py
```
Bitince skor: tarayıcıda `http://127.0.0.1:8099/mock/score`

### GEÇTİ kriterleri (hepsi sağlanmalı)
| Kriter | Beklenen |
|---|---|
| `denied_E` | **82.306 ± 0.5 m** — sapma büyükse DURDUR, ekibe bildir |
| Görev 3 | `_logs/` içinde `[GOREV3] tespit:` satırları (pencere: kare 30–40) |
| `rejected_406` | **0** |
| Kare sayısı | 2256/2256, çökme yok |
| `[SAVUNMA]` satırları | tekil tetiklenmeler (2–3 normal); YÜZLERCESİ varsa DURDUR |

### Koşum sonrası (unutma!)
1. `.env`'i gerçek bilgilere döndür: `copy .env.gercek .env` (sonra `.env.gercek`'i sil)
2. `TAKIM_BAGLANTI_ARAYUZU/_images/` ve `_logs/` klasörlerini sil
   (doğrulama artıkları gerçek oturuma karışmasın)
3. Sonuçları ekibe bildir: **denied E + kare başına süre + [SAVUNMA]/[GOREV3] satırları**

## Sorun giderme

| Belirti | Çözüm |
|---|---|
| `No active session found` | Oturum başlamamış; bekle. |
| `Could not reach the evaluation server` | `.env` URL/kullanıcı/şifre ve interneti kontrol et. |
| `ModuleNotFoundError: integration` | Klasör yapısı bozulmuş; zip'i yapıyı koruyarak aç. |
| Görev 3 `[GOREV3] yükleme başarısız` | Görev 2 çalışmaya devam eder. Logda "git-LFS işaretçisi" geçiyorsa `dinov3_vits16_3/model.safetensors` gerçek dosya değildir (bkz. bölüm 4 uyarısı). |
| Çok yavaş kare hızı | Normal aralık 0.3–0.5 s/kare; Görev 3 penceresi içinde CPU'da 10–60 s/kare olabilir. |
