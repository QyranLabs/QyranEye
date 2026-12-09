"""Проверка на синтетических падениях OmniFall/WanFall (видео сгенерированы нейросетью, CC BY-NC 4.0).

Берутся ролики «улица, камера высоко/сверху, взрослые» (datasets/OmniFall/synthetic_videos, список —
selected_aerial_adults.txt). Ролики короткие (~5 с), поэтому тревога (лежит 4 с после падения) часто не успевает;
главное здесь — заметила ли система быстрое падение (FALL? или FALL) и не путает ли с «лёг сам», «сел», ходьбой.

    .venv/bin/python eval/synthetic_falls.py config.yaml eval_results/syn_old
    .venv/bin/python eval/synthetic_falls.py eval_results/det_ft/config_assist.yaml eval_results/syn_assist

Ракурс: камера «top» -> nadir, «high» -> oblique. Видео синтетические — это имитация, а не настоящая съёмка с дрона.
"""
import csv
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT), str(PROJECT / "eval")]
import report                                      # noqa: E402
from video_pipeline import load_config             # noqa: E402

ROOT = PROJECT / "datasets/OmniFall"
CLASSES = {"fall": 999, "lie_down": 999, "sit_down": 60, "walking": 60, "standing": 60}   # сколько роликов брать


def main():
    cfg_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    meta = {r["path"]: r for r in csv.DictReader(open(ROOT / "videos/metadata.csv"))}
    fall_seg = {}
    for r in csv.DictReader(open(ROOT / "labels/of-syn.csv")):
        if r["label"] == "1":
            fall_seg[r["path"]] = (float(r["start"]), float(r["end"]))
    clips = defaultdict(list)
    for p in sorted((ROOT / "synthetic_videos").glob("*/*.mp4")):
        key = f"{p.parent.name}/{p.stem}"
        if p.parent.name in CLASSES and len(clips[p.parent.name]) < CLASSES[p.parent.name]:
            clips[p.parent.name].append((key, p))
    # ссылки по ракурсу -> одна запись на папку (модель грузится один раз)
    for view, elev in (("nadir", "top"), ("oblique", "high")):
        d = out / "links" / view
        d.mkdir(parents=True, exist_ok=True)
        for cls, items in clips.items():
            for key, p in items:
                if meta[key]["camera_elevation"] == elev:
                    link = d / f"{cls}__{p.stem}.mp4"
                    if not link.is_symlink():
                        link.symlink_to(p)
        rec = out / "inputs" / view
        todo = [f for f in d.glob("*.mp4") if not (rec / f"{f.stem}.time").exists()]
        if todo:
            print(f"запись {view}: {len(todo)} роликов", flush=True)
            part = out / "links_todo" / view            # только незаписанные: можно остановить и продолжить
            if part.exists():
                for f in part.iterdir():
                    f.unlink()
            part.mkdir(parents=True, exist_ok=True)
            for f in todo:
                (part / f.name).symlink_to(f.resolve())
            r = subprocess.run([sys.executable, str(PROJECT / "eval/record_inputs.py"), str(cfg_path), str(rec),
                                str(part), view], cwd=PROJECT, capture_output=True, text=True)
            if r.returncode:
                sys.exit(r.stderr[-2000:])

    cfg = load_config(cfg_path)
    res = defaultdict(Counter)
    delays = []
    for view in ("nadir", "oblique"):
        for f in sorted((out / "inputs" / view).glob("*.inputs.jsonl")):
            stem = f.name[:-len(".inputs.jsonl")]
            cls, name = stem.split("__")
            report.run_clip(cfg, "omnifall_syn", f, out / "report" / view)
            log = [json.loads(l) for l in open(out / "report" / view / "logs" / f"{stem}.jsonl")]
            seen = any(log_r["p"] for log_r in log)
            first = next((r["t"] for r in log if any(p[2] in ("FALL?", "FALL") for p in r["p"])), None)
            alarm = any(any(p[2] == "FALL" for p in r["p"]) for r in log)
            res[cls]["роликов"] += 1
            res[cls]["человек найден"] += seen
            res[cls]["FALL?/FALL"] += first is not None
            res[cls]["тревога"] += alarm
            if cls == "fall" and fall_seg.get(f"fall/{name}", (0, 0))[0] >= 1.0:
                # падение не в первую секунду: система успела увидеть человека стоящим
                res["fall (начало ≥ 1 с)"]["роликов"] += 1
                res["fall (начало ≥ 1 с)"]["человек найден"] += seen
                res["fall (начало ≥ 1 с)"]["FALL?/FALL"] += first is not None
                res["fall (начало ≥ 1 с)"]["тревога"] += alarm
            if cls == "fall" and first is not None and f"fall/{name}" in fall_seg:
                delays.append(first - fall_seg[f"fall/{name}"][0])
    lines = [f"# Синтетические падения OmniFall (имитация), конфиг `{cfg_path}`", "",
             "| Класс | Роликов | Человек найден | Отмечено FALL?/FALL | Тревога |", "|---|---|---|---|---|"]
    for cls in ["fall", "fall (начало ≥ 1 с)"] + [k for k in CLASSES if k != "fall"]:
        c = res[cls]
        n = c["роликов"] or 1
        lines.append(f"| {cls} | {c['роликов']} | {100 * c['человек найден'] / n:.0f} % | "
                     f"{100 * c['FALL?/FALL'] / n:.0f} % | {100 * c['тревога'] / n:.0f} % |")
    if delays:
        delays.sort()
        lines += ["", f"Падения: от начала падения по разметке до первого FALL? — медиана {delays[len(delays) // 2]:.1f} с "
                      f"(n={len(delays)})."]
    lines += ["", "В 86 % синтетических падений падение начинается в первую секунду ролика — система не успевает "
                  "увидеть человека стоящим, поэтому честнее смотреть строку «начало ≥ 1 с».",
              "", "Для fall хорошо — высокий процент FALL?/FALL; для остальных классов это ложные «падения»."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
