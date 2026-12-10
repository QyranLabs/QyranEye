"""
Дообучение детектора людей (YOLO26s) на съёмке с дрона — в Google Colab (бесплатная видеокарта T4).

Почему Colab: на Mac обучение медленное, ноутбук греется, а места на диске мало. Здесь два шага:

1) На Mac — упаковать данные в один zip (картинки копируются прямо в архив, временных копий нет):
       .venv/bin/python research/train_aerial_colab.py pack --out ~/Downloads/qyran_aerial.zip
   Сейчас входят: Okutama-Action (обучающая часть, каждый 20-й кадр) и SARD (Roboflow-экспорт, CC BY 4.0).
   Свои съёмки и Archangel — ключом --extra, когда у них будут рамки (см. ниже). Около 1,8 ГБ.
   Zip и этот файл положить в Google Drive, в папку QyranEye/.

2) В Colab (Среда выполнения -> Сменить среду -> GPU T4), ячейки:
       from google.colab import drive; drive.mount('/content/drive')
       !pip -q install ultralytics==8.4.172
       !python /content/drive/MyDrive/QyranEye/train_aerial_colab.py train
   Чекпоинты пишутся в Drive (QyranEye/runs/). Если Colab оборвал сеанс — та же команда продолжит с last.pt.
   Итог: QyranEye/qyran_aerial_best.pt в Drive -> скачать в runs/detect/aerial_colab/weights/best.pt на Mac.

Деление train/val — ПО ВИДЕО, а не по кадрам (соседние кадры почти одинаковы: случайное деление кадров
даёт завышенную оценку):
- Okutama: 7 проверочных видео те же, что в tools/make_det_dataset.py; тестовые ролики системы
  (TestSetVideos) сюда не попадают вообще.
- SARD: в экспорте Roboflow нет номера видео, а его деление train/valid/test случайное по кадрам.
  Кадры названы gss<номер> по порядку съёмки, поэтому режем на блоки по 100 подряд идущих кадров
  и целые блоки отдаём в val (каждый 5-й). Это приближение к делению по видео, а не точное.
- --extra: папка <источник>/<группа>/{images,labels} в формате YOLO (группа = одно видео);
  каждая 5-я группа -> val. Так подключаются свои съёмки и Archangel после конвертации.

Не входят по решению команды: HERIDAL, VisDrone, C2A. FlyPose — без лицензии, только для опытов, не сюда.
Лицензии: Okutama CC BY-NC-SA 3.0 (некоммерческое), SARD CC BY 4.0 — веса для конкурса, не для продажи.

После обучения проверить на Mac (детектор менять в config.yaml только после этих проверок и OK команды):
    .venv/bin/python eval/detect_by_size.py --variants base --model runs/detect/aerial_colab/weights/best.pt
и всю систему с этим детектором (eval/report.py на записанных входах не годится: там детектор уже отработал).
"""
import argparse
import csv
import io
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
IMG_EXT = {".jpg", ".jpeg", ".png"}
OKUTAMA_VAL = {"1.1.4", "1.2.8", "2.1.4", "2.2.2", "1.1.3", "1.2.7", "2.2.9"}   # как в tools/make_det_dataset.py


# ---------------------------------------------------------------- pack (Mac)

def okutama_items(det_dir):
    """tools/make_det_dataset.py уже поделил по видео; картинки там — ссылки на кадры."""
    for split in ("train", "val"):
        for img in sorted((det_dir / "images" / split).glob("*.jpg")):
            video = img.stem.rsplit("_", 1)[0]
            assert (video in OKUTAMA_VAL) == (split == "val"), img
            yield "okutama", video, split, img.resolve(), det_dir / "labels" / split / f"{img.stem}.txt"


def sard_items(sard_dir, block, val_every):
    """Все кадры SARD (train+valid+test Roboflow) в одну кучу, деление блоками подряд идущих кадров."""
    for img in sorted(p for p in sard_dir.glob("*/images/*") if p.suffix.lower() in IMG_EXT):
        m = re.match(r"[a-z]+(\d+)_", img.name)
        if not m:
            raise SystemExit(f"SARD: не понял номер кадра в {img.name}")
        b = int(m.group(1)) // block
        split = "val" if b % val_every == 2 else "train"
        yield "sard", f"block{b:03d}", split, img, img.parent.parent / "labels" / f"{img.stem}.txt"


def extra_items(extra_dir, val_every):
    for src in sorted(p for p in extra_dir.iterdir() if p.is_dir()):
        for i, grp in enumerate(sorted(p for p in src.iterdir() if p.is_dir())):
            split = "val" if i % val_every == val_every - 1 else "train"
            for img in sorted(p for p in (grp / "images").glob("*") if p.suffix.lower() in IMG_EXT):
                yield src.name, grp.name, split, img, grp / "labels" / f"{img.stem}.txt"


def pack(a):
    items = list(okutama_items(Path(a.okutama)))
    items += list(sard_items(Path(a.sard), a.sard_block, a.val_every))
    if a.extra:
        items += list(extra_items(Path(a.extra), a.val_every))
    if a.limit:                                   # проба: по a.limit кадров на источник и деление
        seen = Counter()
        items = [it for it in items if (seen.update([(it[0], it[2])]) or seen[(it[0], it[2])] <= a.limit)]

    groups = {}                                   # проверка: ни одна группа не попала в оба набора
    for src, grp, split, *_ in items:
        if groups.setdefault((src, grp), split) != split:
            raise SystemExit(f"группа {src}/{grp} и в train, и в val")

    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    rows = [("file", "source", "group", "split", "boxes")]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:   # jpg уже сжаты: без сжатия быстрее
        for src, grp, split, img, lab in items:
            name = f"{src}__{grp}__{img.stem}".replace(" ", "_")
            z.write(img, f"data/{split}/images/{name}{img.suffix.lower()}")
            text = lab.read_text() if lab.exists() else ""          # нет файла = людей нет
            lines = [l for l in text.splitlines() if l.strip()]
            bad = [l for l in lines if len(l.split()) != 5]
            if bad:
                raise SystemExit(f"{lab}: не формат YOLO (класс x y w h): {bad[0]!r}")
            lines = ["0 " + l.split(maxsplit=1)[1] for l in lines]    # один класс: человек
            z.writestr(f"data/{split}/labels/{name}.txt", "\n".join(lines) + ("\n" if lines else ""))
            rows.append((name, src, grp, split, len(lines)))
            stats[(src, split, "img")] += 1
            stats[(src, split, "box")] += len(lines)
        buf = io.StringIO()
        csv.writer(buf).writerows(rows)
        z.writestr("data/manifest.csv", buf.getvalue())

    for src in sorted({k[0] for k in stats}):
        ng = {s: len({g for (sr, g), sp in groups.items() if sr == src and sp == s}) for s in ("train", "val")}
        print(f"{src:8s} train: {stats[(src, 'train', 'img')]} кадров, {stats[(src, 'train', 'box')]} людей, "
              f"{ng['train']} групп | val: {stats[(src, 'val', 'img')]} кадров, "
              f"{stats[(src, 'val', 'box')]} людей, {ng['val']} групп")
    print(f"-> {out} ({out.stat().st_size / 1e9:.2f} ГБ)")


# ---------------------------------------------------------------- train (Colab)

def train(a):
    from ultralytics import YOLO

    drive = Path(a.drive)
    work = Path(a.work)
    data_dir = work / "data"
    if not (data_dir / "manifest.csv").exists():
        zp = Path(a.zip) if a.zip else drive / "qyran_aerial.zip"
        print(f"распаковка {zp} -> {work}", flush=True)
        work.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp) as z:
            z.extractall(work)
    yaml = work / "data.yaml"
    yaml.write_text(f"path: {data_dir}\ntrain: train/images\nval: val/images\nnames:\n  0: person\n")

    project = drive / "runs"
    last = project / a.name / "weights" / "last.pt"
    if last.exists() and not a.fresh:
        print(f"продолжаю с {last}", flush=True)
        try:
            YOLO(str(last)).train(resume=True)
        except AssertionError as e:            # обучение уже закончено — сразу к проверке
            print(e)
    else:
        YOLO(a.model).train(
            data=str(yaml), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
            project=str(project), name=a.name, exist_ok=True,
            patience=a.patience, fraction=a.fraction,
            single_cls=True,
            fliplr=0.5, flipud=0.5,    # с дрона человек выглядит одинаково в любую сторону
            degrees=0.0,               # поворот делает рамку шире человека
            scale=0.6,                 # люди разного размера
            mosaic=1.0, close_mosaic=5,
            hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
            optimizer="AdamW", lr0=a.lr0, warmup_epochs=1,   # дообучение: шаг небольшой
            freeze=a.freeze or None,
            workers=a.workers, seed=0, deterministic=True, plots=True,
        )                              # last.pt пишется каждую эпоху: если Colab оборвал сеанс — продолжим

    best = project / a.name / "weights" / "best.pt"
    m = YOLO(str(best)).val(data=str(yaml), imgsz=a.imgsz, batch=a.batch, device=a.device,
                            single_cls=True, plots=False, project=str(work / "val"), name="best")
    print(f"val (видео, которых не было в обучении): mAP50 {m.box.map50:.3f}, mAP50-95 {m.box.map:.3f}, "
          f"точность {m.box.mp:.3f}, полнота {m.box.mr:.3f}")
    shutil.copy(best, drive / "qyran_aerial_best.pt")
    print(f"-> {drive / 'qyran_aerial_best.pt'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pack", help="на Mac: собрать zip с данными")
    p.add_argument("--okutama", default=str(PROJECT / "okutama_train/det_dataset"),
                   help="набор из tools/make_det_dataset.py")
    p.add_argument("--sard", default=str(PROJECT / "datasets/SARD"), help="Roboflow-экспорт SARD (train/valid/test)")
    p.add_argument("--extra", help="<источник>/<видео>/{images,labels} в формате YOLO: свои съёмки, Archangel")
    p.add_argument("--out", default="~/Downloads/qyran_aerial.zip")
    p.add_argument("--sard-block", type=int, default=100, help="SARD: кадров подряд в одном блоке")
    p.add_argument("--val-every", type=int, default=5, help="каждая N-я группа -> val")
    p.add_argument("--limit", type=int, default=0, help="проба: не больше N кадров на источник и набор")

    t = sub.add_parser("train", help="в Colab: обучить")
    t.add_argument("--drive", default="/content/drive/MyDrive/QyranEye", help="папка в Google Drive")
    t.add_argument("--zip", help="по умолчанию <drive>/qyran_aerial.zip")
    t.add_argument("--work", default="/content/aerial", help="куда распаковать (диск Colab, быстрее Drive)")
    t.add_argument("--model", default="yolo26s.pt", help="с какой модели начинаем (та же, что в config.yaml)")
    t.add_argument("--name", default="aerial_colab")
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--patience", type=int, default=10)
    t.add_argument("--imgsz", type=int, default=1280, help="кадры Okutama 1280x720 — без сжатия")
    t.add_argument("--batch", type=int, default=8, help="T4 (15 ГБ) при 1280")
    t.add_argument("--fraction", type=float, default=1.0)
    t.add_argument("--freeze", type=int, default=0)
    t.add_argument("--lr0", type=float, default=0.0005)
    t.add_argument("--device", default="0")
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--fresh", action="store_true", help="не продолжать с last.pt, начать заново")

    a = ap.parse_args()
    pack(a) if a.cmd == "pack" else train(a)


if __name__ == "__main__":
    main()
