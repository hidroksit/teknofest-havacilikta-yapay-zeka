import argparse
import os
import sys
import time
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2
from scipy.ndimage import maximum_filter

# Proje kökünü import yoluna ekle (her dizinden çalıştırılabilsin)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.search import ReferenceMatcher
from src.backbone import DinoBackbone

# CPU performansı için tüm çekirdekleri kullan
if not torch.cuda.is_available():
    torch.set_num_threads(os.cpu_count() or 4)

# --- 1. YARDIMCI FONKSİYONLAR ---
def nms(boxes, scores, iou_threshold=0.15):
    if len(boxes) == 0:
        return []
    boxes_arr = np.array(boxes)
    scores_arr = np.array(scores)
    x1, y1, x2, y2 = boxes_arr[:, 0], boxes_arr[:, 1], boxes_arr[:, 2], boxes_arr[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores_arr.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= iou_threshold)[0]
        order = order[inds + 1]
    return keep


def find_local_maxima(sim_map, threshold=0.22, neighborhood_size=3):
    # scipy maximum_filter: pure Python döngüsünün ~50-100x hızlı vektörize karşılığı
    local_max = maximum_filter(sim_map, size=neighborhood_size, mode='constant', cval=0.0) == sim_map
    peaks_mask = local_max & (sim_map >= threshold)
    rows, cols = np.where(peaks_mask)
    if len(rows) == 0:
        return []
    peaks = [(int(r), int(c), float(sim_map[r, c])) for r, c in zip(rows, cols)]
    peaks.sort(key=lambda x: x[2], reverse=True)
    return peaks


# --- 2. ANA TESPİT FONKSİYONLARI ---
def detect_hybrid(image, matcher, model, device, threshold=0.30, coarse_thresh=0.22, win_sizes=None, iou_threshold=0.15, pad_percent=0.15, max_candidates=4, max_coarse_size=448, tighten_ratio=0.70):
    if win_sizes is None:
        win_sizes = [128, 224, 320]
    
    img_w, img_h = image.size
    start = time.time()
    ps = model.patch_size

    # 1. Kaba Tarama (Coarse Search)
    scale_coarse = max_coarse_size / max(img_w, img_h)
    w_coarse = (int(img_w * scale_coarse) // ps) * ps
    h_coarse = (int(img_h * scale_coarse) // ps) * ps
    w_coarse, h_coarse = max(w_coarse, ps), max(h_coarse, ps)

    # OpenCV ile hızlı resize
    img_np = np.array(image)
    coarse_np = cv2.resize(img_np, (w_coarse, h_coarse), interpolation=cv2.INTER_LINEAR)
    
    coarse_tensor = torch.from_numpy(coarse_np).permute(2, 0, 1).float().div(255.0).to(device)
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
    coarse_tensor = (coarse_tensor - mean_t) / std_t
    coarse_tensor = coarse_tensor.unsqueeze(0)

    with torch.inference_mode():
        patch_tokens = F.normalize(model.patch_tokens(coarse_tensor), p=2, dim=2)
        max_sims, _ = matcher.search_max(patch_tokens[0])

    n_w = w_coarse // ps
    n_h = h_coarse // ps
    sim_map = max_sims.view(n_h, n_w).cpu().numpy()

    peaks = find_local_maxima(sim_map, threshold=coarse_thresh, neighborhood_size=3)
    candidates = []
    for r, c, val in peaks:
        cx_orig = int((c + 0.5) * ps * (img_w / w_coarse))
        cy_orig = int((r + 0.5) * ps * (img_h / h_coarse))
        candidates.append((cx_orig, cy_orig, val))

    # Aday tepe noktasını sınırla
    top_candidates = candidates[:max_candidates]

    # 2. Hassas Arama (Fine Search)
    fine_crops = []
    fine_coords = []
    for cx, cy, _ in top_candidates:
        for ws in win_sizes:
            x1 = max(0, cx - ws // 2)
            y1 = max(0, cy - ws // 2)
            x2 = min(img_w, x1 + ws)
            y2 = min(img_h, y1 + ws)
            if x2 - x1 < ws: x1 = max(0, x2 - ws)
            if y2 - y1 < ws: y1 = max(0, y2 - ws)
            
            # OpenCV ile crop ve resize
            crop_np = img_np[y1:y2, x1:x2]
            crop_resized = cv2.resize(crop_np, (224, 224), interpolation=cv2.INTER_LINEAR)
            
            crop_tensor = torch.from_numpy(crop_resized).permute(2, 0, 1).float().div(255.0).to(device)
            crop_tensor = (crop_tensor - mean_t) / std_t
            fine_crops.append(crop_tensor)
            fine_coords.append((x1, y1, x2, y2))

    f_boxes, f_scores, f_labels = [], [], []
    if fine_crops:
        fine_tensor = torch.stack(fine_crops)
        batch_size = 64
        with torch.inference_mode():
            for idx in range(0, len(fine_tensor), batch_size):
                batch = fine_tensor[idx : idx + batch_size]
                emb = F.normalize(model(batch), p=2, dim=1)
                max_sims, batch_labels = matcher.search_max(emb)
                for b_i in range(len(batch)):
                    score = max_sims[b_i].item()
                    if score >= threshold:
                        f_boxes.append(fine_coords[idx + b_i])
                        f_scores.append(score)
                        f_labels.append(int(batch_labels[b_i]))

    if f_boxes:
        keep = nms(f_boxes, f_scores, iou_threshold=iou_threshold)
        f_boxes = [f_boxes[k] for k in keep]
        f_scores = [f_scores[k] for k in keep]
        f_labels = [f_labels[k] for k in keep]

    detections = []
    for box, score, lbl_id in zip(f_boxes, f_scores, f_labels):
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        pad_w = int(bw * pad_percent)
        pad_h = int(bh * pad_percent)
        detections.append({
            "x1": max(0, x1 - pad_w),
            "y1": max(0, y1 - pad_h),
            "x2": min(img_w, x2 + pad_w),
            "y2": min(img_h, y2 + pad_h),
            "score": score,
            "label": matcher.label_name(lbl_id),
            "label_id": lbl_id,
        })
    # --- Kutu daraltma (z-ekseni/irtifa olcek degisimine karsi) ---
    # Pencere boyutu buyuk secilse bile kutuyu benzerlik haritasindaki nesneye sikistir.
    ph_w = img_w / n_w if n_w else img_w
    ph_h = img_h / n_h if n_h else img_h
    tightened = []
    for det in detections:
        c1 = max(0, int(det["x1"] / ph_w)); r1 = max(0, int(det["y1"] / ph_h))
        c2 = min(n_w, int(det["x2"] / ph_w) + 1); r2 = min(n_h, int(det["y2"] / ph_h) + 1)
        if c2 <= c1 or r2 <= r1:
            tightened.append(det); continue
        sub = sim_map[r1:r2, c1:c2]
        peak = float(sub.max())
        mask = sub >= tighten_ratio * peak
        ys, xs = np.where(mask)
        if len(xs) == 0:
            tightened.append(det); continue
        nx1 = int((c1 + int(xs.min())) * ph_w); ny1 = int((r1 + int(ys.min())) * ph_h)
        nx2 = int((c1 + int(xs.max()) + 1) * ph_w); ny2 = int((r1 + int(ys.max()) + 1) * ph_h)
        # sadece pencere kutusu icinde kucult (nesne gercekten buyukse dokunma)
        nx1 = max(det["x1"], nx1); ny1 = max(det["y1"], ny1)
        nx2 = min(det["x2"], nx2); ny2 = min(det["y2"], ny2)
        if nx2 - nx1 >= 4 and ny2 - ny1 >= 4:
            det = dict(det)
            det["x1"], det["y1"], det["x2"], det["y2"] = nx1, ny1, nx2, ny2
        tightened.append(det)
    detections = tightened

    detections.sort(key=lambda d: d["score"], reverse=True)
    return detections, time.time() - start


def suppress_overlaps(detections, iou_thr=0.45, contain_thr=0.80):
    """Ust uste binen ve ic ice gecen kutulari eler (sinif-bagimsiz).
    Yuksek skorlu kutu kalir; cok ortusen (IoU) veya buyuk olcude onun
    icinde kalan (contain) dusuk skorlu kutular atilir."""
    if not detections:
        return detections
    dets = sorted(detections, key=lambda d: d["score"], reverse=True)
    kept = []
    for d in dets:
        dx1, dy1, dx2, dy2 = d["x1"], d["y1"], d["x2"], d["y2"]
        da = max(1, (dx2 - dx1) * (dy2 - dy1))
        drop = False
        for k in kept:
            ix1, iy1 = max(dx1, k["x1"]), max(dy1, k["y1"])
            ix2, iy2 = min(dx2, k["x2"]), min(dy2, k["y2"])
            iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
            inter = iw * ih
            if inter <= 0:
                continue
            ka = max(1, (k["x2"] - k["x1"]) * (k["y2"] - k["y1"]))
            iou = inter / (da + ka - inter)
            if iou > iou_thr or inter / da > contain_thr:
                drop = True
                break
        if not drop:
            kept.append(d)
    return kept


def refine_boxes(image, detections, matcher, model, device, tight_ratio=0.68, ctx=0.20, trim=0.04, res=448):
    """Kutuyu nesne sinirina oturtur (adaptif Otsu + tepe-bilesen + kenar soyma).
    Cevreden 'ctx' kadar baglam alir, benzerlik haritasini piksele yukseltir,
    Otsu ile nesne/arka plani ayirir, 'tight_ratio' tabaniyla dusuk halayi keser,
    'trim' orani kadar maskeyi asindirarak (erode) kenardaki benzerlik halesini
    soyar -> kutu nesnenin disina tasmaz. Sadece tepe noktasini iceren bilesen alinir.
    tight_ratio: sikilik tabani | ctx: baglam payi | trim: kenar soyma orani."""
    if not detections:
        return detections
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
    img_np = np.array(image)
    W, H = image.size
    ps = model.patch_size
    out = []
    for det in detections:
        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        bw, bh = x2 - x1, y2 - y1
        if bw < 8 or bh < 8:
            out.append(det); continue
        ex, ey = int(bw * ctx), int(bh * ctx)
        cx1, cy1 = max(0, x1 - ex), max(0, y1 - ey)
        cx2, cy2 = min(W, x2 + ex), min(H, y2 + ey)
        cw_px, ch_px = cx2 - cx1, cy2 - cy1
        if cw_px < 16 or ch_px < 16:
            out.append(det); continue
        crop = img_np[cy1:cy2, cx1:cx2]
        scale = float(res) / max(cw_px, ch_px)
        rw = max(ps, (int(cw_px * scale) // ps) * ps)
        rh = max(ps, (int(ch_px * scale) // ps) * ps)
        crop_r = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_LINEAR)
        t = torch.from_numpy(crop_r).permute(2, 0, 1).float().div(255.0).to(device)
        t = ((t - mean_t) / std_t).unsqueeze(0)
        with torch.inference_mode():
            pt = F.normalize(model.patch_tokens(t), p=2, dim=2)
            ms, _ = matcher.search_max(pt[0])
        nh, nw = rh // ps, rw // ps
        sm = ms.view(nh, nw).cpu().numpy().astype(np.float32)
        sm_up = cv2.resize(sm, (cw_px, ch_px), interpolation=cv2.INTER_CUBIC)
        peak = float(sm_up.max())
        rng = float(sm_up.max() - sm_up.min())
        if rng < 1e-6:
            out.append(det); continue
        u8 = ((sm_up - sm_up.min()) / rng * 255.0).astype(np.uint8)
        _, mask = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask[sm_up < tight_ratio * peak] = 0          # dusuk-benzerlik halesini kes
        mask = mask.astype(np.uint8)
        # kenar halesini soy: maskeyi hafifce asindir (mask'i yok etmezse uygula)
        ker = int(round(min(cw_px, ch_px) * trim))
        if ker >= 2:
            k = ker | 1
            eroded = cv2.erode(mask, np.ones((k, k), np.uint8), iterations=1)
            if int(eroded.sum()) > 0:
                mask = eroded
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n <= 1:
            out.append(det); continue
        pr, pc = np.unravel_index(int(np.argmax(sm_up)), sm_up.shape)
        comp = int(labels[pr, pc])
        if comp == 0:
            comp = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        L = stats[comp, cv2.CC_STAT_LEFT]; T = stats[comp, cv2.CC_STAT_TOP]
        Wc = stats[comp, cv2.CC_STAT_WIDTH]; Hc = stats[comp, cv2.CC_STAT_HEIGHT]
        nx1 = max(0, cx1 + int(L)); ny1 = max(0, cy1 + int(T))
        nx2 = min(W, cx1 + int(L + Wc)); ny2 = min(H, cy1 + int(T + Hc))
        if nx2 - nx1 < 4 or ny2 - ny1 < 4:
            out.append(det); continue
        det = dict(det)
        det["x1"], det["y1"], det["x2"], det["y2"] = nx1, ny1, nx2, ny2
        out.append(det)
    return out


# --- 3. GÖRSEL ÜZERİNE ÇİZİM ---
def draw_results(image, detections):
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except IOError:
        font = ImageFont.load_default()

    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        draw.rectangle([x1, y1, x2, y2], outline="green", width=4)
        label = det.get("label", "")
        caption = f"{label} | {det['score']:.2f}" if label else f"Skor: {det['score']:.2f}"
        draw.text((x1, max(0, y1 - 25)), caption, fill="green", font=font)
    return image


def main():
    parser = argparse.ArgumentParser(description="DINOv2 Manuel Tespit Betiği")
    parser.add_argument("--ref", type=str, nargs="+", required=True, help="Bir veya birden fazla referans nesne görselinin yolu")
    parser.add_argument("--target", type=str, required=True, help="Hedef fotoğrafın yolu")
    parser.add_argument("--output", type=str, default="output_result.png", help="Kaydedilecek çıktı görselinin yolu")
    parser.add_argument("--thresh", type=float, default=0.45, help="Benzerlik eşiği (0.10 - 0.90)")
    parser.add_argument("--coarse-thresh", type=float, default=0.22, help="Kaba tarama eşiği (0.10 - 0.50)")
    parser.add_argument("--pad", type=float, default=0.0, help="Kutu genişletme oranı (0.0 - 0.50)")
    parser.add_argument("--candidates", type=int, default=4, help="Hibrit aramada maksimum aday sayısı")
    parser.add_argument("--sizes", type=int, nargs="+", default=[128, 224, 320], help="Tarama pencere boyutları")
    parser.add_argument("--backbone", type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dinov3_vits16_3"), help="Model klasörü yolu")
    parser.add_argument("--multi", action="store_true", help="Karede birden fazla tespit (varsayilan: tek)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"[INFO] Calisma birimi: GPU ({torch.cuda.get_device_name(0)})")
    else:
        print(f"[INFO] Calisma birimi: CPU ({os.cpu_count()} cekirdek)")
    print(f"[INFO] Backbone yukleniyor: {args.backbone} ({device})...")
    model = DinoBackbone(args.backbone).to(device)

    # Referans ve hedef gorselleri kontrol et / yukle
    for ref_path in args.ref:
        if not os.path.exists(ref_path):
            print(f"[ERROR] Referans gorsel bulunamadi: {ref_path}")
            return
    if not os.path.exists(args.target):
        print(f"[ERROR] Hedef gorsel bulunamadi: {args.target}")
        return

    target_img = Image.open(args.target).convert("RGB")

    transform_224 = transforms.Compose([
        transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def embed_reference(ref_img, n_rot=12):
        """Cok-acili donus (0..360) + yatay aynalama varyasyonlarinin embedding'leri."""
        variations = [ref_img.rotate(360.0 * k / n_rot, expand=True, fillcolor=(128, 128, 128))
                      for k in range(n_rot)]
        variations.append(ref_img.transpose(Image.FLIP_LEFT_RIGHT))
        vecs = []
        for v_img in variations:
            tensor = transform_224(v_img).unsqueeze(0).to(device)
            with torch.inference_mode():
                vecs.append(F.normalize(model(tensor), p=2, dim=1))
        return torch.cat(vecs, dim=0)

    print(f"[INFO] {len(args.ref)} referans icin FAISS arama bankasi hazirlaniyor...")
    matcher = ReferenceMatcher(dim=model.dim)
    for ref_path in args.ref:
        ref_img = Image.open(ref_path).convert("RGB")
        name = os.path.splitext(os.path.basename(ref_path))[0]
        matcher.add_reference(embed_reference(ref_img), name=name)
    matcher.build()
    print(f"[INFO] {matcher}")

    print("[INFO] Tarama yapiliyor (Yontem: hibrit)...")
    detections, elapsed = detect_hybrid(
        target_img, matcher, model, device,
        threshold=args.thresh,
        coarse_thresh=args.coarse_thresh,
        win_sizes=args.sizes,
        pad_percent=args.pad,
        max_candidates=args.candidates
    )

    detections = refine_boxes(target_img, detections, matcher, model, device)
    detections = suppress_overlaps(detections)
    if not args.multi:
        detections = detections[:1]
    print(f"[INFO] Arama {elapsed:.2f} saniyede tamamlandi.")
    print(f"[INFO] Tespit Edilen Nesne Sayisi: {len(detections)}")

    if detections:
        for idx, det in enumerate(detections):
            print(f"  - Nesne {idx + 1} [{det.get('label', '?')}]: Kutu: ({det['x1']}, {det['y1']}) -> ({det['x2']}, {det['y2']}), Skor: {det['score']:.4f}")

        result_img = draw_results(target_img, detections)
        result_img.save(args.output)
        print(f"[INFO] Sonuc gorseli '{args.output}' olarak kaydedildi.")
    else:
        print("[WARN] Hicbir nesne tespit edilemedi. Esik degerini dusurmeyi deneyin.")


if __name__ == "__main__":
    main()
