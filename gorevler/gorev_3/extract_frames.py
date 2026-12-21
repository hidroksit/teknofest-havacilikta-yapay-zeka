"""
extract_frames.py — Videodan kare cikarir (dataset olusturmak icin).
Ornek:
  python extract_frames.py --video THYZ_2026_Ornek_Veri_1.MP4 --out kareler --stride 20
  python extract_frames.py --video video.mp4 --out kareler --fps 1     # saniyede 1 kare
"""
import argparse, os
import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="kareler", help="Karelerin kaydedilecegi klasor")
    ap.add_argument("--stride", type=int, default=0, help="Her N. kareyi al (0 = --fps kullan)")
    ap.add_argument("--fps", type=float, default=1.0, help="Saniyede kac kare cikarilsin (stride=0 ise)")
    ap.add_argument("--max", type=int, default=300, help="En fazla kac kare")
    ap.add_argument("--prefix", default="frame", help="Dosya adi oneki")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"[ERROR] Video acilamadi: {args.video}"); return
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = args.stride if args.stride > 0 else max(1, int(round(vfps / args.fps)))
    print(f"[INFO] video fps={vfps:.1f}, her {stride}. kare aliniyor")

    idx = saved = 0
    while saved < args.max:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            fn = os.path.join(args.out, f"{args.prefix}_{saved:04d}.jpg")
            # Unicode-guvenli yazim (Turkce karakterli yollarda cv2.imwrite sessizce basarisiz olur)
            ok2, buf = cv2.imencode(".jpg", frame)
            if ok2:
                buf.tofile(fn)
                saved += 1
            else:
                print(f"[WARN] kare kodlanamadi: {fn}")
        idx += 1
    cap.release()
    print(f"[INFO] {saved} kare -> {args.out}/")


if __name__ == "__main__":
    main()
