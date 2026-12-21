"""
evaluate.py — mAP + FPS olcer (SAF NUMPY; pycocotools/torchmetrics GEREKMEZ).
=============================================================================
Ground-truth JSON:
{
  "images": [
    {"file": "frame_0000.jpg", "boxes": [[x1,y1,x2,y2], ...], "labels": ["direk", ...]},
    ...
  ]
}
- "labels" = --ref dosyalarinin uzantisiz adi.
- box'lar orijinal piksel [x1,y1,x2,y2].

Tek ayar:
  python evaluate.py --ref direk.png --gt gt.json --method patch --thresh 0.20
Otomatik arama:
  python evaluate.py --ref direk.png --gt gt.json --sweep --min-fps 7.5
"""
import argparse, os, sys, time, json
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.search import ReferenceMatcher
from src.backbone import DinoBackbone
from src.enhance import enhance as enhance_img
from run_detection import detect_hybrid, refine_boxes, suppress_overlaps

TF = transforms.Compose([
    transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def embed_reference(img, model, device, n_rot=12):
    vs = [img.rotate(360.0 * k / n_rot, expand=True, fillcolor=(128, 128, 128)) for k in range(n_rot)]
    vs.append(img.transpose(Image.FLIP_LEFT_RIGHT))
    out = []
    for v in vs:
        t = TF(v).unsqueeze(0).to(device)
        with torch.inference_mode():
            out.append(F.normalize(model(t), p=2, dim=1))
    return torch.cat(out, 0)


def load_gt(gt_path):
    gt = json.load(open(gt_path, encoding="utf-8"))["images"]
    base = os.path.dirname(os.path.abspath(gt_path))
    imgs = []
    for item in gt:
        fp = item["file"]
        if not os.path.isabs(fp):
            fp = os.path.join(base, fp)
        imgs.append((Image.open(fp).convert("RGB"), item.get("boxes", []), item.get("labels", [])))
    return imgs


# ---------------- SAF NUMPY mAP ----------------
def _iou_1_to_m(box, boxes):
    if len(boxes) == 0:
        return np.zeros(0)
    b = np.array(boxes, dtype=float); a = np.array(box, dtype=float)
    x1 = np.maximum(a[0], b[:, 0]); y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[2], b[:, 2]); y2 = np.minimum(a[3], b[:, 3])
    iw = np.clip(x2 - x1, 0, None); ih = np.clip(y2 - y1, 0, None)
    inter = iw * ih
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def _ap_101(rec, prec):
    ap = 0.0
    for t in np.linspace(0, 1, 101):
        p = prec[rec >= t].max() if np.any(rec >= t) else 0.0
        ap += p / 101.0
    return ap


def compute_map(preds, gts, classes, iou_thrs):
    per_iou = {}
    for iou_thr in iou_thrs:
        aps = []
        for cls in classes:
            gt_cls, npos = [], 0
            for gi in gts:
                gb = [b for (b, l) in gi if l == cls]
                gt_cls.append(gb); npos += len(gb)
            if npos == 0:
                continue
            matched = [np.zeros(len(g), bool) for g in gt_cls]
            entries = []
            for i, pi in enumerate(preds):
                for (box, score, l) in pi:
                    if l == cls:
                        entries.append((score, i, box))
            entries.sort(key=lambda e: -e[0])
            tp = np.zeros(len(entries)); fp = np.zeros(len(entries))
            for k, (score, i, box) in enumerate(entries):
                gb = gt_cls[i]
                if len(gb) == 0:
                    fp[k] = 1; continue
                ious = _iou_1_to_m(box, gb)
                j = int(np.argmax(ious))
                if ious[j] >= iou_thr and not matched[i][j]:
                    tp[k] = 1; matched[i][j] = True
                else:
                    fp[k] = 1
            tpc = np.cumsum(tp); fpc = np.cumsum(fp)
            rec = tpc / npos
            prec = tpc / np.maximum(tpc + fpc, 1e-9)
            aps.append(_ap_101(rec, prec))
        per_iou[iou_thr] = float(np.mean(aps)) if aps else 0.0
    map50 = per_iou.get(0.5, 0.0)
    map75 = per_iou.get(0.75, 0.0)
    mmap = float(np.mean([per_iou[t] for t in iou_thrs])) if iou_thrs else 0.0
    return mmap, map50, map75


IOU_THRS = [round(0.5 + 0.05 * i, 2) for i in range(10)]  # 0.50..0.95


def eval_config(images, matcher, model, device, name2id, method, thresh, tight, refine, res=448, sam=None, enh='none'):
    preds_all, gts_all, times = [], [], []
    classes = sorted(set(name2id.values()))
    for i, (img, gboxes, glabels) in enumerate(images):
        t0 = time.time()
        if enh != 'none':
            img = Image.fromarray(enhance_img(np.array(img), enh))
        dets, _ = detect_hybrid(img, matcher, model, device, threshold=thresh, pad_percent=0.0, max_coarse_size=res)
        if sam is not None:
            dets = sam.refine(img, dets)
        elif refine:
            dets = refine_boxes(img, dets, matcher, model, device, tight_ratio=tight, res=res)
        dets = suppress_overlaps(dets)
        dets = dets[:1]  # yarisma: kare basina tek tespit
        if i > 0:
            times.append(time.time() - t0)
        preds_all.append([([d["x1"], d["y1"], d["x2"], d["y2"]], float(d["score"]),
                           int(d.get("label_id", name2id.get(d.get("label", ""), 0)))) for d in dets])
        gts_all.append([([b[0], b[1], b[2], b[3]], name2id.get(l, -1)) for b, l in zip(gboxes, glabels)])
    mmap, map50, map75 = compute_map(preds_all, gts_all, classes, IOU_THRS)
    fps = (len(times) / sum(times)) if times else 0.0
    return mmap, map50, map75, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", nargs="+", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--method", choices=["hybrid"], default="hybrid")
    ap.add_argument("--thresh", type=float, default=0.20)
    ap.add_argument("--res", type=int, default=672, help="Kaba tarama cozunurlugu")
    ap.add_argument("--tight", type=float, default=0.68)
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--min-fps", type=float, default=7.5)
    ap.add_argument("--backbone", type=str, default="dinov2_vits14")
    ap.add_argument("--sam", action="store_true", help="Matcher: DINO bul + SAM kutu")
    ap.add_argument("--enhance", default="none", choices=["none","auto","clahe","lowlight","dehaze","denoise","unsharp"], help="Goruntu iyilestirme modu")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Cihaz: {'GPU '+torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}")
    model = DinoBackbone(args.backbone).to(device)

    matcher = ReferenceMatcher(dim=model.dim)
    for p in args.ref:
        matcher.add_reference(embed_reference(Image.open(p).convert("RGB"), model, device),
                              name=os.path.splitext(os.path.basename(p))[0])
    matcher.build()
    name2id = {n: i for i, n in enumerate(matcher.label_names)}
    print(f"[INFO] {matcher} | siniflar: {name2id}")

    images = load_gt(args.gt)
    print(f"[INFO] {len(images)} dogrulama karesi yuklendi\n")
    sam = None
    if args.sam:
        from src.sam import SamRefiner
        sam = SamRefiner()
        print("[INFO] Matcher modu: SAM kutu aktif")

    if not args.sweep:
        m, m50, m75, fps = eval_config(images, matcher, model, device, name2id,
                                       args.method, args.thresh, args.tight, not args.no_refine, args.res, sam, args.enhance)
        print("================ SONUC ================")
        print(f"method={args.method} thresh={args.thresh} tight={args.tight} refine={not args.no_refine}")
        print(f"mAP@0.50     : {m50:.4f}")
        print(f"mAP@[.5:.95] : {m:.4f}")
        print(f"mAP@0.75     : {m75:.4f}")
        print(f"Ortalama hiz : {fps:.1f} FPS")
        print("======================================")
        return

    ress = [448, 672, 896, 1120]
    configs = []
    for method in ["hybrid"]:
        for res in ress:
            configs.append((method, res, False, 0.0))   # refine YOK
            configs.append((method, res, True, 0.50))    # hafif refine
    rows = []
    print(f"{'method':7} {'res':5} {'refine':7} {'mAP50':7} {'mAP':7} {'FPS':6}")
    print("-" * 48)
    for (method, res, refine, tight) in configs:
        m, m50, m75, fps = eval_config(images, matcher, model, device, name2id,
                                       method, args.thresh, tight, refine, res)
        rows.append((method, res, refine, tight, m50, m, fps))
        print(f"{method:7} {res:<5} {str(refine):7} {m50:7.4f} {m:7.4f} {fps:6.1f}")
    ok = [r for r in rows if r[6] >= args.min_fps]
    pool = ok if ok else rows
    best = max(pool, key=lambda r: r[4])
    print("\n================ EN IYI AYAR ================")
    if not ok:
        print(f"(UYARI: hicbiri {args.min_fps} FPS'i tutmadi)")
    print(f"method={best[0]}  res={best[1]}  refine={best[2]}  tight={best[3]}")
    print(f"mAP@0.50={best[4]:.4f}  mAP@[.5:.95]={best[5]:.4f}  FPS={best[6]:.1f}")
    print("=============================================")


if __name__ == "__main__":
    main()
