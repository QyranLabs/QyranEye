"""Увеличенные куски кадров: учим детектор находить крупных людей (дрон низко, 5 м).

В Okutama и SARD люди мелкие (обычно 30–120 px), и дообученный на них детектор перестаёт видеть людей крупнее
~300 px. Здесь из кадров с разметкой вырезаются куски так, чтобы выбранный человек занимал 30–70 % высоты куска,
и кусок растягивается до 1280x720. Рамки остальных людей переносятся (если в кусок попало ≥ 50 % рамки).
Минус: растянутая картинка мягче настоящей съёмки вблизи — это честно отмечаем в результатах.

  python tools/make_zoom_crops.py datasets/SARD/train datasets/zoom_sard/train --per-image 1
  python tools/make_zoom_crops.py datasets/SARD/valid datasets/zoom_sard/valid --per-image 1
"""
import argparse
import random
from pathlib import Path

from PIL import Image

OUT_W, OUT_H = 1280, 720


def read_boxes(txt, w, h):
    boxes = []
    if txt.exists():
        for line in txt.read_text().split("\n"):
            p = line.split()
            if len(p) == 5:
                cx, cy, bw, bh = (float(v) for v in p[1:])
                boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", help="папка с images/ и labels/ (формат YOLO)")
    ap.add_argument("out")
    ap.add_argument("--per-image", type=int, default=1)
    ap.add_argument("--min-h", type=float, default=40, help="брать людей не ниже стольких px в исходном кадре")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    src, out = Path(a.src), Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    n_img = n_box = 0
    for img_path in sorted((src / "images").glob("*.jpg")):
        im = Image.open(img_path)
        w, h = im.size
        boxes = read_boxes(src / "labels" / (img_path.stem + ".txt"), w, h)
        big = [b for b in boxes if b[3] - b[1] >= a.min_h]
        for k in range(min(a.per_image, len(big))):
            x1, y1, x2, y2 = rnd.choice(big)
            ch = (y2 - y1) / rnd.uniform(0.3, 0.7)           # человек = 30–70 % высоты куска
            cw = ch * OUT_W / OUT_H
            if cw > w or ch > h:
                continue
            cx = rnd.uniform(max(x2 - cw, 0), min(x1, w - cw))  # человек целиком внутри куска
            cy = rnd.uniform(max(y2 - ch, 0), min(y1, h - ch))
            sx, sy = OUT_W / cw, OUT_H / ch
            lines = []
            for bx1, by1, bx2, by2 in boxes:
                ix1, iy1 = max(bx1, cx), max(by1, cy)
                ix2, iy2 = min(bx2, cx + cw), min(by2, cy + ch)
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                if (ix2 - ix1) * (iy2 - iy1) < 0.5 * (bx2 - bx1) * (by2 - by1):
                    continue                                   # почти целиком за краем — не учим на обрывке
                nx1, ny1, nx2, ny2 = (ix1 - cx) * sx, (iy1 - cy) * sy, (ix2 - cx) * sx, (iy2 - cy) * sy
                lines.append(f"0 {(nx1 + nx2) / 2 / OUT_W:.6f} {(ny1 + ny2) / 2 / OUT_H:.6f} "
                             f"{(nx2 - nx1) / OUT_W:.6f} {(ny2 - ny1) / OUT_H:.6f}")
            name = f"{img_path.stem}_z{k}"
            im.crop((round(cx), round(cy), round(cx + cw), round(cy + ch))).resize(
                (OUT_W, OUT_H), Image.LANCZOS).save(out / "images" / f"{name}.jpg", quality=92)
            (out / "labels" / f"{name}.txt").write_text("\n".join(lines) + "\n")
            n_img += 1
            n_box += len(lines)
    print(f"{out}: {n_img} кусков, {n_box} рамок")


if __name__ == "__main__":
    main()
