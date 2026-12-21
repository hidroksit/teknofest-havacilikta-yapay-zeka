"""SAHI A/B karşılaştırma — SAHI gerçekten daha iyi mi, GÖREREK karar ver.

Ne yapar: örnek videodan birkaç kare alır, Task1Pipeline'ı SAHI KAPALI ve SAHI
AÇIK iki kez çalıştırır, sınıf başına tespit sayısını ve kare başı süreyi kıyaslar.
Nesne ground-truth'u olmadığı için mAP HESAPLAMAZ; ama SAHI'nin küçük-insan
recall'ini artırıp artırmadığına dair net bir sinyal verir.

Çalıştırma (kendi makinende, venv aktifken):
    venv\\Scripts\\activate
    pip install sahi            # SAHI için şart
    python sahi_ab_test.py

Yorum:
  - "Insan" sayısı AÇIK'ta belirgin artıp Taşıt/UAP/UAI ~aynı kalıyorsa
    SAHI işe yarıyor -> config.USE_SAHI=True bırak.
  - Sayılar patlıyor (çok fazla, sahte gibi) ise -> config.USE_SAHI=False yap.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
G1 = os.path.join(HERE, "gorevler", "gorev_1")
sys.path.insert(0, G1)

import cv2
from task1 import config
from task1.pipeline import Task1Pipeline

VIDEO = os.path.join(HERE, "veri", "Ornek-Veri-1-RGB.MP4")
N = 50        # kaç kare test edilsin (SAHI açık koşum ~kare başı 2-3 sn)
STEP = 4      # her 4. kare (30fps -> 7.5fps, yarışma akışı)
START = 120   # baştan biraz ileri (nesnelerin göründüğü bölge)
NAMES = {0: "Tasit", 1: "Insan", 2: "UAP", 3: "UAI"}


def grab_frames(video, n, step, start):
    """Videoyu ASCII göreli adla açar (Türkçe klasör yolu sorununu bypass eder),
    kareleri 1920x1080'e (yarışma çözünürlüğü) ölçekler."""
    d, name = os.path.split(video)
    cwd = os.getcwd()
    os.chdir(d)
    try:
        cap = cv2.VideoCapture(name)
        frames, idx, taken = [], 0, 0
        while taken < n:
            ret, fr = cap.read()
            if not ret:
                break
            if idx >= start and (idx - start) % step == 0:
                frames.append((idx, cv2.resize(fr, (1920, 1080))))
                taken += 1
            idx += 1
        cap.release()
    finally:
        os.chdir(cwd)
    return frames


def run(use_sahi, frames):
    config.USE_SAHI = use_sahi
    pipe = Task1Pipeline()                       # build_detector() config.USE_SAHI'yi okur
    sahi_ok = getattr(pipe.detector, "_sahi_model", None) is not None
    counts = {0: 0, 1: 0, 2: 0, 3: 0}
    t0 = time.time()
    for idx, fr in frames:
        dets = pipe.process(frame_bgr=fr, image_url=f"frame_{idx:06d}",
                            video_name="AB_TEST")
        for d in dets:
            counts[d.team_cls] = counts.get(d.team_cls, 0) + 1
    return counts, (time.time() - t0), sahi_ok


def main():
    if not os.path.exists(VIDEO):
        print(f"Video bulunamadi: {VIDEO}")
        return
    frames = grab_frames(VIDEO, N, STEP, START)
    print(f"{len(frames)} kare yuklendi (1920x1080)\n")

    print("SAHI KAPALI kosuyor...")
    c_off, t_off, _ = run(False, frames)
    print("SAHI ACIK kosuyor... (yavas, sabir)")
    c_on, t_on, sahi_ok = run(True, frames)

    print("\n===== SONUC =====")
    print(f"{'sinif':8}  {'KAPALI':>7}  {'ACIK':>6}  {'fark':>6}")
    for k in (0, 1, 2, 3):
        off, on = c_off.get(k, 0), c_on.get(k, 0)
        print(f"{NAMES[k]:8}  {off:7}  {on:6}  {on - off:+6}")
    print(f"\nSAHI gercekten aktif mi: {sahi_ok}"
          f"{'' if sahi_ok else '   <-- FALSE! pip install sahi GEREKIR'}")
    n = max(1, len(frames))
    print(f"Sure/kare: KAPALI {t_off / n * 1000:.0f} ms  |  ACIK {t_on / n * 1000:.0f} ms")
    print("\nYORUM:")
    print("  Insan farki belirgin (+) ve digerleri ~ayni  -> SAHI iyi, ACIK birak.")
    print("  Sayilar asiri patliyor (sahte gibi)          -> config.USE_SAHI=False.")


if __name__ == "__main__":
    main()
