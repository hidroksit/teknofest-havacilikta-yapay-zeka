"""
voc_to_gt.py — LabelImg/makesense PascalVOC (.xml) etiketlerini evaluate.py'nin
gt.json formatina cevirir.

Kullanim:
  python voc_to_gt.py --voc etiketler --images kareler --out gt.json

- --voc    : .xml dosyalarinin klasoru
- --images : goruntulerin klasoru
- "name" alani (sinif adi) referans dosya adlariyla ayni olmali (uzantisiz).
"""
import argparse, os, glob, json
import xml.etree.ElementTree as ET


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc", required=True, help=".xml etiket klasoru")
    ap.add_argument("--images", required=True, help="goruntu klasoru")
    ap.add_argument("--out", default="gt.json")
    args = ap.parse_args()

    images = []
    for xmlf in sorted(glob.glob(os.path.join(args.voc, "*.xml"))):
        root = ET.parse(xmlf).getroot()
        fn = root.findtext("filename")
        img_path = os.path.join(args.images, fn) if fn else None
        if not img_path or not os.path.exists(img_path):
            stem = os.path.splitext(os.path.basename(xmlf))[0]
            cand = glob.glob(os.path.join(args.images, stem + ".*"))
            img_path = cand[0] if cand else None
        if not img_path or not os.path.exists(img_path):
            print(f"[ATLA] goruntu bulunamadi: {fn or os.path.basename(xmlf)}")
            continue

        boxes, labels = [], []
        for obj in root.findall("object"):
            name = obj.findtext("name")
            bb = obj.find("bndbox")
            x1 = int(float(bb.findtext("xmin"))); y1 = int(float(bb.findtext("ymin")))
            x2 = int(float(bb.findtext("xmax"))); y2 = int(float(bb.findtext("ymax")))
            boxes.append([x1, y1, x2, y2]); labels.append(name)
        images.append({"file": os.path.abspath(img_path), "boxes": boxes, "labels": labels})

    json.dump({"images": images}, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n_obj = sum(len(im["boxes"]) for im in images)
    print(f"{len(images)} kare, {n_obj} kutu yazildi -> {args.out}")
    if images:
        siniflar = sorted({l for im in images for l in im["labels"]})
        print("Siniflar:", siniflar)


if __name__ == "__main__":
    main()
