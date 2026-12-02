"""Перезаписать ВСЕ наборы eval/report.py с другим конфигом (например, другим детектором).

Для каждого ролика из eval_results/inputs/<набор>/ находит исходное видео и записывает входы заново
с тем же ракурсом, что в старой записи (чтобы отличался только детектор). Потом:
    .venv/bin/python eval/report.py --inputs <выходная папка>

    .venv/bin/python eval/record_all.py eval_results/det_ft/config_newdet.yaml eval_results/inputs_newdet
"""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
OLD = PROJECT / "eval_results/inputs"


def sources():
    m = {}
    for s in ["heldout", "untouched", "okutama_lying"]:
        for row in csv.DictReader(open(PROJECT / f"eval/sets/{s}.csv")):
            m[(s, Path(row["video"]).stem)] = PROJECT / row["video"]
    for f in (PROJECT / "okutama_train/val_videos").glob("*.mp4"):
        m[("val", f.stem)] = f
    for s, d in [("nomad", "nomad/clips"), ("nomad_full", "nomad/full"),
                 ("drone", "test_videos/drone"), ("pexels", "test_videos/pexels")]:
        for f in (PROJECT / d).glob("*.mp4"):
            m[(s, f.stem)] = f
    # Полные видео NOMAD могли быть удалены (ссылки в nomad/full ведут в «Загрузки») — тогда берём начало из
    # nomad/clips_4k (36 и 42 с) под тем же именем; результат по этим роликам короче старой записи.
    for f in (PROJECT / "nomad/full").glob("*.mp4"):
        if not f.exists():
            short = sorted((PROJECT / "nomad/clips_4k").glob(f.stem.split("_from")[0] + "_*.mp4"))
            if short:
                link = PROJECT / "eval_results/nomad_short_links" / f.name
                link.parent.mkdir(parents=True, exist_ok=True)
                if not link.is_symlink():
                    link.symlink_to(short[0])
                m[("nomad_full", f.stem)] = link
    # MOD20 записан под именами <группа>_<класс>_<номер в отсортированной папке класса> (проверено по длительности).
    # record_inputs называет запись по имени файла, поэтому делаем ссылки с такими именами.
    links = PROJECT / "eval_results/mod20_links"
    links.mkdir(parents=True, exist_ok=True)
    root = PROJECT / "datasets/MOD20"
    for row in csv.DictReader(open(root / "useful_clips.csv")):
        video = root / row["video"]
        cls = video.parent.name
        stem = f'{row["group"]}_{cls}_{sorted(p.name for p in video.parent.iterdir()).index(video.name):03d}'
        link = links / f"{stem}.mp4"
        if not link.exists():
            link.symlink_to(video)
        m[("mod20", stem)] = link
    return m


def main():
    cfg, out = sys.argv[1], Path(sys.argv[2])
    src = sources()
    jobs = []
    for d in sorted(p for p in OLD.iterdir() if p.is_dir()):
        for f in sorted(d.glob("*.inputs.jsonl")):
            stem = f.name[:-len(".inputs.jsonl")]
            view = json.loads(open(f).readline())["meta"]["view"] or "auto"
            jobs.append((d.name, stem, view))
    missing = [(s, st) for s, st, _ in jobs if (s, st) not in src]
    if missing:
        sys.exit(f"нет исходных видео: {missing}")
    t0 = time.time()
    for i, (s, stem, view) in enumerate(jobs, 1):
        if (out / s / f"{stem}.inputs.jsonl").exists() and (out / s / f"{stem}.time").exists():
            continue                                   # уже записан (можно продолжить после остановки)
        print(f"[{i}/{len(jobs)}] {s}/{stem} ({view}), прошло {(time.time() - t0) / 60:.0f} мин", flush=True)
        r = subprocess.run([sys.executable, str(PROJECT / "eval/record_inputs.py"), cfg, str(out / s),
                            str(src[(s, stem)]), view], capture_output=True, text=True, cwd=PROJECT)
        if r.returncode:
            print(f"ОШИБКА {s}/{stem}:\n{r.stderr[-1500:]}", flush=True)
            sys.exit(1)
    print(f"готово: {len(jobs)} роликов за {(time.time() - t0) / 60:.0f} мин", flush=True)


if __name__ == "__main__":
    main()
