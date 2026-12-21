"""
app.py — DINOv3 + SAM Referans Nesne Tespiti (Sabit Ayarlar)
=============================================================
Tek referans görseli, hedef görselde bulunur.
Backbone: Yerel DINOv3 (dinov3_vits16_3)
Kutu: SAM (Matcher) — DINO bulur, SAM piksel-hassas kutu çıkarır
Tüm parametreler sabittir, kullanıcı seçimi yoktur.
"""
import sys, os, time
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFont

from src.search import ReferenceMatcher
from src.backbone import DinoBackbone
from run_detection import detect_hybrid, suppress_overlaps

st.set_page_config(page_title="DINO Referans Tespit", page_icon="🔍", layout="wide")

# ============================================================
# SABİT PARAMETRELER — Kullanıcı değiştiremez
# ============================================================
BACKBONE = os.path.join(PROJECT_ROOT, "dinov3_vits16_3")
THRESHOLD = 0.45
COARSE_THRESH = 0.22
RESOLUTION = 672
WIN_SIZES = [128, 224, 320]
MAX_CANDIDATES = 4
TIGHTEN_RATIO = 0.75
TEK_TESPIT = True

TF = transforms.Compose([
    transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@st.cache_resource(show_spinner=False)
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with st.spinner("DINOv3 modeli yükleniyor..."):
        return DinoBackbone(BACKBONE).to(device), device


@st.cache_resource(show_spinner=False)
def load_sam():
    from src.sam import SamRefiner
    with st.spinner("SAM (MobileSAM) yükleniyor (ilk seferde iner)..."):
        return SamRefiner()


def embed_reference(img, model, device, n_rot=12):
    vs = [img.rotate(360.0 * k / n_rot, expand=True, fillcolor=(128, 128, 128)) for k in range(n_rot)]
    vs.append(img.transpose(Image.FLIP_LEFT_RIGHT))
    out = []
    for v in vs:
        t = TF(v).unsqueeze(0).to(device)
        with torch.inference_mode():
            out.append(F.normalize(model(t), p=2, dim=1))
    return torch.cat(out, 0)


def draw(image, dets):
    im = image.copy(); d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("arial.ttf", max(16, int(im.size[0] * 0.02)))
    except IOError:
        font = ImageFont.load_default()
    for det in dets:
        d.rectangle([det["x1"], det["y1"], det["x2"], det["y2"]], outline="lime", width=4)
        d.text((det["x1"], max(0, det["y1"] - 22)),
               f'{det.get("label", "")} {det["score"]:.2f}', fill="lime", font=font)
    return im


def main():
    st.title("🔍 DINO Referans Nesne Tespiti")

    with st.sidebar:
        st.header("⚙️ Sabit Ayarlar")
        st.info("Tüm parametreler sabittir — değiştirilemez.")
        st.markdown(f"""
        | Parametre | Değer |
        |---|---|
        | **Backbone** | DINOv3 ViT-S/16 (yerel) |
        | **Kutu yöntemi** | SAM (Matcher) |
        | **Benzerlik eşiği** | `{THRESHOLD}` |
        | **Kaba tarama eşiği** | `{COARSE_THRESH}` |
        | **Çözünürlük** | `{RESOLUTION}` |
        | **Pencere boyutları** | `{WIN_SIZES}` |
        | **Maks aday** | `{MAX_CANDIDATES}` |
        | **Kutu daraltma** | `{TIGHTEN_RATIO}` |
        | **Tek tespit** | `{TEK_TESPIT}` |
        """)

    c1, c2 = st.columns(2)
    with c1:
        ref_file = st.file_uploader("📌 Referans nesne (tek görsel)", type=["jpg", "jpeg", "png", "bmp", "webp"])
    with c2:
        tgt_file = st.file_uploader("🖼️ Hedef görsel", type=["jpg", "jpeg", "png", "bmp", "webp"])

    ref_img = Image.open(ref_file).convert("RGB") if ref_file else None
    tgt_img = Image.open(tgt_file).convert("RGB") if tgt_file else None
    pc1, pc2 = st.columns(2)
    if ref_img:
        pc1.image(ref_img, caption="Referans", use_container_width=True)
    if tgt_img:
        pc2.image(tgt_img, caption="Hedef", use_container_width=True)

    if ref_img and tgt_img and st.button("🚀 Tespit Et", use_container_width=True):
        try:
            model, device = load_model()
        except Exception as e:
            st.error(f"Model yüklenemedi: {e}")
            return
        st.caption(f"🖥️ Cihaz: {'GPU '+torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'} | "
                   f"backbone: DINOv3 ViT-S/16 (patch {model.patch_size})")
        with st.spinner("Referans hazırlanıyor..."):
            matcher = ReferenceMatcher(dim=model.dim)
            matcher.add_reference(embed_reference(ref_img, model, device),
                                  name=os.path.splitext(ref_file.name)[0])
            matcher.build()
        t0 = time.time()
        dets, _ = detect_hybrid(tgt_img, matcher, model, device,
                                threshold=THRESHOLD, coarse_thresh=COARSE_THRESH,
                                win_sizes=WIN_SIZES, iou_threshold=0.15,
                                pad_percent=0.0, max_candidates=MAX_CANDIDATES,
                                max_coarse_size=RESOLUTION, tighten_ratio=TIGHTEN_RATIO)
        try:
            dets = load_sam().refine(tgt_img, dets)
        except Exception as e:
            st.warning(f"SAM yapılamadı ({e}); Hibrit kutu kullanıldı.")
        dets = suppress_overlaps(dets)
        if TEK_TESPIT:
            dets = dets[:1]
        elapsed = time.time() - t0

        m1, m2, m3 = st.columns(3)
        m1.metric("🎯 Tespit", len(dets))
        m2.metric("⭐ Skor", f'{dets[0]["score"]:.3f}' if dets else "-")
        m3.metric("⚡ Süre", f"{elapsed:.2f} sn")
        if dets:
            st.image(draw(tgt_img, dets), caption=f"{len(dets)} tespit", use_container_width=True)
        else:
            st.warning("Tespit yok.")


    # ---------------- VIDEO ----------------
    st.markdown("---")
    st.subheader("🎬 Video Üzerinde Tespit")
    if not ref_img:
        st.info("Önce yukarıdan bir referans nesne görseli yükleyin.")
    else:
        vcol1, vcol2 = st.columns(2)
        with vcol1:
            video_url = st.text_input("Video URL / yerel dosya yolu",
                                      placeholder="C:/klasor/video.mp4  veya  https://.../video.mp4")
        with vcol2:
            video_file = st.file_uploader("veya video yükle", type=["mp4", "avi", "mov", "mkv"], key="vid")
        vc1, vc2 = st.columns(2)
        v_stride = vc1.slider("Kare atlama (yalnızca işleme hızı)", 1, 15, 3)
        v_max = vc2.slider("Maks kare (yalnızca işleme)", 50, 3000, 300, 50)

        if st.button("🎬 Videoyu İşle", use_container_width=True):
            import cv2, json, tempfile, urllib.request
            src = None
            if video_file is not None:
                src = os.path.join(tempfile.gettempdir(), "giris_" + video_file.name)
                with open(src, "wb") as _f:
                    _f.write(video_file.getbuffer())
            elif video_url.strip():
                u = os.path.expanduser(video_url.strip().strip('"').strip("'"))
                if u.lower().startswith(("http://", "https://")):
                    src = os.path.join(tempfile.gettempdir(), "giris_video.mp4")
                    with st.spinner("Video indiriliyor..."):
                        try:
                            urllib.request.urlretrieve(u, src)
                        except Exception as e:
                            st.error(f"İndirilemedi: {e}"); src = None
                else:
                    src = u
            if not src or not os.path.exists(src):
                st.error(f"Video bulunamadı (denenen yol: {src!r}).")
            else:
                try:
                    model, device = load_model()
                except Exception as e:
                    st.error(f"Model yüklenemedi: {e}"); st.stop()
                with st.spinner("Referans hazırlanıyor..."):
                    matcher = ReferenceMatcher(dim=model.dim)
                    matcher.add_reference(embed_reference(ref_img, model, device),
                                          name=os.path.splitext(ref_file.name)[0])
                    matcher.build()
                sam = load_sam()
                cap = cv2.VideoCapture(src)
                if not cap.isOpened():
                    st.error("Video açılamadı (codec/URL sorunu olabilir).")
                else:
                    fps_in = cap.get(cv2.CAP_PROP_FPS) or 7.5
                    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    out_path = os.path.join(tempfile.gettempdir(), "sonuc_video.mp4")
                    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps_in / max(1, v_stride), (W, H))
                    prog = st.progress(0, text="İşleniyor...")
                    results = []; idx = 0; processed = 0; t0 = time.time()
                    while processed < v_max:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        if idx % v_stride == 0:
                            im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                            dets, _ = detect_hybrid(im, matcher, model, device,
                                                    threshold=THRESHOLD, coarse_thresh=COARSE_THRESH,
                                                    win_sizes=WIN_SIZES, iou_threshold=0.15,
                                                    pad_percent=0.0, max_candidates=MAX_CANDIDATES,
                                                    max_coarse_size=RESOLUTION, tighten_ratio=TIGHTEN_RATIO)
                            try:
                                dets = sam.refine(im, dets)
                            except Exception:
                                pass
                            dets = suppress_overlaps(dets)
                            if TEK_TESPIT:
                                dets = dets[:1]
                            for d in dets:
                                results.append({"frame": idx, "label": d.get("label", "?"),
                                                "score": round(float(d["score"]), 4),
                                                "box": [d["x1"], d["y1"], d["x2"], d["y2"]]})
                                cv2.rectangle(frame, (d["x1"], d["y1"]), (d["x2"], d["y2"]), (0, 255, 0), 3)
                                cv2.putText(frame, f'{d.get("label", "?")} {d["score"]:.2f}',
                                            (d["x1"], max(15, d["y1"] - 7)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                            writer.write(frame); processed += 1
                            prog.progress(min(processed / v_max, 1.0),
                                          text=f"Kare {processed} | {processed / max(time.time() - t0, 1e-9):.1f} FPS")
                        idx += 1
                    cap.release(); writer.release(); prog.empty()
                    st.success(f"Bitti: {processed} kare, {len(results)} tespit, "
                               f"ort {processed / max(time.time() - t0, 1e-9):.1f} FPS")
                    with open(out_path, "rb") as _vf:
                        vb = _vf.read()
                    st.video(vb)
                    st.download_button("⬇️ Sonuç videosu", vb, file_name="sonuc_video.mp4", mime="video/mp4")
                    st.download_button("⬇️ Sonuç JSON",
                                       json.dumps(results, ensure_ascii=False, indent=1).encode("utf-8"),
                                       file_name="sonuclar.json", mime="application/json")


if __name__ == "__main__":
    main()
