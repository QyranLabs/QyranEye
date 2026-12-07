"""Проверка своей съёмки ДО обработки: видео читаются, частота кадров постоянная, разметка без ошибок.
Детектор не запускается, работает за секунды.

    .venv/bin/python tools/check_footage.py                       # fimi/videos + fimi/labels.csv
    .venv/bin/python tools/check_footage.py --videos DIR --labels FILE

Видео: разрешение, кадры/с, кодек, длительность; ПОСТОЯННАЯ ли частота кадров (система считает время как
номер кадра / кадры в секунду — при переменной частоте время тревог «плывёт»); не обрезан ли файл.
Разметка: те же правила, что в eval/fall_recall.py, плюс: видео существует, время внутри видео, kind и view
из списка, view совпадает с папкой (fimi/videos/<view>/), падение лежит >= 7 с, действия одного человека не
перекрываются, у каждого видео есть разметка. Ошибка -> код выхода 1; предупреждение -> только сообщение.
"""
import argparse
import csv
import json
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median

P = Path(__file__).resolve().parent.parent
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
COLS = ["video", "set", "person", "view", "height_m", "kind", "start_s", "end_s", "note"]
KINDS = {"fall", "fast_lie", "slow_lie", "short_fall", "sit", "squat", "bag", "pushups", "yoga", "walk", "normal"}
MIN_LIE_S = 7.0


def probe(path):
    """Свойства видео через ffprobe (без декодирования кадров) или, если его нет, через OpenCV."""
    info = {"err": ""}
    if shutil.which("ffprobe"):
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=codec_name,width,height,avg_frame_rate,pix_fmt:format=duration",
                            "-of", "json", str(path)], capture_output=True, text=True)
        try:
            j = json.loads(r.stdout or "{}")
            s = j["streams"][0]
            n, d = (s["avg_frame_rate"].split("/") + ["1"])[:2]
            info.update(codec=s.get("codec_name"), w=s.get("width"), h=s.get("height"), pix=s.get("pix_fmt", ""),
                        fps=float(n) / float(d) if float(d) else 0.0, dur=float(j["format"].get("duration", 0)))
        except (KeyError, IndexError, ValueError, ZeroDivisionError):
            info["err"] = (r.stderr.strip().splitlines() or ["не читается"])[-1]
            return info
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                            "-of", "csv=p=0", str(path)], capture_output=True, text=True)
        pts = sorted(float(x) for x in r.stdout.split() if x.replace(".", "", 1).replace("-", "", 1).isdigit())
        if r.stderr.strip():
            info["err"] = r.stderr.strip().splitlines()[-1]
        info["n"] = len(pts)
        gaps = [b - a for a, b in zip(pts, pts[1:]) if b > a]
        if len(gaps) > 10:
            m = median(gaps)
            info["vfr_share"] = sum(abs(g - m) > 0.25 * m for g in gaps) / len(gaps)
            info["max_gap"], info["gap"] = max(gaps), m
            info["last_t"] = pts[-1]
        return info
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        info["err"] = "не открывается"
        return info
    fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    info.update(codec="?", w=int(cap.get(3)), h=int(cap.get(4)), pix="", fps=fps, dur=n / fps if fps else 0, n=int(n))
    cap.release()
    return info


def main():
    ap = argparse.ArgumentParser(description="Проверка видео и разметки до обработки")
    ap.add_argument("--videos", default=str(P / "fimi/videos"))
    ap.add_argument("--labels", default=str(P / "fimi/labels.csv"))
    a = ap.parse_args()
    errors, warns = [], []
    root = Path(a.videos)
    videos = {p.name: p for p in sorted(root.rglob("*")) if p.suffix.lower() in VIDEO_EXTS}

    print(f"=== видео в {root}: {len(videos)} ===")
    dur = {}
    for name, p in videos.items():
        i = probe(p)
        if "fps" not in i:
            errors.append(f"{name}: не читается ({i['err']})")
            continue
        dur[name] = i["dur"]
        line = (f"{p.relative_to(root)}: {i['w']}x{i['h']} {i['fps']:.2f} кадр/с {i['codec']} {i['pix']} "
                f"{i['dur']:.1f} с")
        print(line)
        if i.get("vfr_share", 0) > 0.01 or i.get("max_gap", 0) > 2.5 * i.get("gap", 1e9):
            warns.append(f"{name}: частота кадров ПЕРЕМЕННАЯ ({100 * i['vfr_share']:.0f} % интервалов отличаются, "
                         f"обычный {i['gap'] * 1000:.0f} мс, самый длинный {i['max_gap'] * 1000:.0f} мс) — время тревог может сдвинуться; снимайте "
                         f"с постоянной частотой (iPhone: выключить «Авто FPS»)")
        if i["err"]:
            warns.append(f"{name}: ffprobe сообщает об ошибке: {i['err']} — файл мог обрезаться")
        if i.get("last_t") and i["dur"] and i["last_t"] < 0.97 * i["dur"] - 1:
            warns.append(f"{name}: кадры кончаются на {i['last_t']:.1f} с из {i['dur']:.1f} с — файл обрезан?")
        if i["fps"] and i["fps"] > 31:
            warns.append(f"{name}: {i['fps']:.0f} кадр/с — обработка примерно вдвое дольше, чем при 30")
        if p.parent != root and p.parent.name not in ("oblique", "nadir"):
            warns.append(f"{name}: лежит в папке {p.parent.name}, а не в oblique/ или nadir/")

    print(f"\n=== разметка {a.labels} ===")
    lp = Path(a.labels)
    rows = list(csv.DictReader(open(lp, encoding="utf-8-sig"))) if lp.exists() else []
    if not lp.exists():
        errors.append(f"нет файла разметки {lp}")
    elif rows and set(COLS) - set(rows[0]):
        errors.append(f"в разметке нет столбцов: {', '.join(sorted(set(COLS) - set(rows[0])))}")
        rows = []
    sets, spans = defaultdict(set), defaultdict(list)
    for n, r in enumerate(rows, 2):
        where = f"строка {n} ({r['video']} {r['kind']} {r['start_s']})"
        try:
            s, e = float(r["start_s"]), float(r["end_s"])
        except ValueError:
            errors.append(f"{where}: start_s и end_s должны быть числами (секунды)")
            continue
        if e <= s:
            errors.append(f"{where}: end_s должно быть больше start_s")
        if r["set"] not in ("tune", "test"):
            errors.append(f"{where}: set должен быть tune или test")
        if r["kind"] not in KINDS:
            errors.append(f"{where}: неизвестный kind «{r['kind']}» (можно: {', '.join(sorted(KINDS))})")
        if r["view"] not in ("oblique", "nadir"):
            errors.append(f"{where}: view должен быть oblique или nadir")
        try:
            float(r["height_m"])
        except ValueError:
            warns.append(f"{where}: height_m не число — отчёт по высотам будет неполным")
        if not r["person"].strip():
            warns.append(f"{where}: не указан person")
        sets[r["video"]].add(r["set"])
        v = videos.get(r["video"])
        if v is None:
            errors.append(f"{where}: видео {r['video']} не найдено в {root}")
        else:
            if v.parent.name in ("oblique", "nadir") and v.parent.name != r["view"]:
                errors.append(f"{where}: view {r['view']}, а видео лежит в {v.parent.name}/ (обработается не тем ракурсом)")
            if r["video"] in dur and e > dur[r["video"]] + 0.5:
                errors.append(f"{where}: end_s {e} больше длины видео {dur[r['video']]:.1f} с")
        if r["kind"] == "fall" and e - s < MIN_LIE_S:
            warns.append(f"{where}: падение размечено короче {MIN_LIE_S:.0f} с — тревога (через 4 с) может не успеть")
        spans[(r["video"], r["person"])].append((s, e, n))
    for v, s in sets.items():
        if len(s) > 1:
            errors.append(f"{v}: одно видео и в tune, и в test")
    for (v, person), sp in spans.items():
        sp.sort()
        for (s1, e1, n1), (s2, e2, n2) in zip(sp, sp[1:]):
            if s2 < e1:
                warns.append(f"{v}, человек {person}: строки {n1} и {n2} перекрываются по времени")
    unlabeled = sorted(set(videos) - {r["video"] for r in rows})
    if unlabeled:
        warns.append(f"видео без разметки (в оценку не попадут): {', '.join(unlabeled)}")
    kinds = defaultdict(int)
    for r in rows:
        kinds[(r["set"], r["kind"])] += 1
    for st in ("tune", "test"):
        k = {kd: c for (s, kd), c in kinds.items() if s == st}
        if k:
            print(f"{st}: " + ", ".join(f"{kd} {c}" for kd, c in sorted(k.items())))
    if not rows and lp.exists():
        print("разметка пустая")

    print()
    for w in warns:
        print("ПРЕДУПРЕЖДЕНИЕ:", w)
    for e in errors:
        print("ОШИБКА:", e)
    print(f"\nИтог: ошибок {len(errors)}, предупреждений {len(warns)}"
          + (" — можно обрабатывать (main.py)" if not errors and videos else ""))
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
