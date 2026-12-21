"""
run_enhance.py — Goruntu iyilestirmeyi test et (sure + kalite metrikleri).
Tek gorsel:
  python run_enhance.py --input kare.jpg --mode auto --out enh.jpg
Klasor (ortalama sure + metrik):
  python run_enhance.py --input kareler_secili --mode auto
"""
import argparse, os, sys, glob, time
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.enhance import enhance_stats


def load_rgb(path):
    arr = np.fromfile(path, dtype=np.uint8)          # Unicode-guvenli
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_pair(orig, enh, path):
    both = np.concatenate([orig, enh], axis=1)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(both, cv2.COLOR_RGB2BGR))
    if ok:
        buf.tofile(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="gorsel ya da klasor")
    ap.add_argument("--mode", default="auto",
                    choices=["auto", "clahe", "lowlight", "dehaze", "denoise", "unsharp", "none"])
    ap.add_argument("--out", default="enh_out", help="cikti (tek gorsel: dosya, klasor: klasor)")
    args = ap.parse_args()

    if os.path.isdir(args.input):
        files = sorted(glob.glob(os.path.join(args.input, "*.jpg")) +
                       glob.glob(os.path.join(args.input, "*.png")))
        os.makedirs(args.out, exist_ok=True)
        tot_ms = 0.0; modes = {}
        for f in files:
            img = load_rgb(f)
            out, st = enhance_stats(img, args.mode)
            tot_ms += st["ms"]; modes[st["mod"]] = modes.get(st["mod"], 0) + 1
            save_pair(img, out, os.path.join(args.out, "onceki_sonraki_" + os.path.basename(f)))
        n = max(1, len(files))
        print(f"{len(files)} kare | ort {tot_ms/n:.1f} ms/kare | ~{1000*n/max(tot_ms,1e-9):.1f} FPS")
        print("secilen modlar:", modes)
        print(f"onceki|sonraki gorseller -> {args.out}/")
    else:
        img = load_rgb(args.input)
        out, st = enhance_stats(img, args.mode)
        print(f"mod={st['mod']} | {st['ms']:.1f} ms")
        print(f"kontrast  {st['kontrast'][0]:.0f} -> {st['kontrast'][1]:.0f}")
        print(f"parlaklik {st['parlaklik'][0]:.0f} -> {st['parlaklik'][1]:.0f}")
        print(f"keskinlik {st['keskinlik'][0]:.0f} -> {st['keskinlik'][1]:.0f}")
        save_pair(img, out, args.out if args.out.endswith((".jpg", ".png")) else args.out + ".jpg")
        print(f"onceki|sonraki -> {args.out}")


if __name__ == "__main__":
    main()
