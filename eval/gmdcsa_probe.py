"""Настоящие падения против «лёг сам» и «сел» на GMDCSA-24 (метки OmniFall), без изменения логики.

GMDCSA-24 (Zenodo 12921216, CC BY 4.0): комната, одна камера высоко на стене, 4 человека.
Метки по времени — OmniFall `labels/GMDCSA24.csv` (fall=1, sit_down=3, lie_down=5).
Деление по людям заморожено до прогона: dev = Subject_1, Subject_4; holdout = Subject_2, Subject_3.

    .venv/bin/python eval/gmdcsa_probe.py config.yaml datasets/GMDCSA24 eval_results/gmdcsa [dev|holdout|all]

1) записывает входы логики (ракурс oblique) для роликов с fall / lie_down / sit_down;
2) прогоняет логику и пишет по ролику: был ли FALL?, тревога FALL, LYING, CHECK, задержка от начала события;
3) eval/probe_fall_signals.py -> signals.csv (скорость перехода по каждому «стоит -> лежит»).
Итог — summary.md в выходной папке.
"""
import csv
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT), str(PROJECT / "eval")]
import report                                       # noqa: E402
from video_pipeline import load_config              # noqa: E402

LABELS = PROJECT / "datasets/OmniFall/labels/GMDCSA24.csv"
CLASSES = {1: "fall", 5: "lie_down", 3: "sit_down"}
SPLIT = {"1": "dev", "4": "dev", "2": "holdout", "3": "holdout"}


def find_video(root, path):
    """Subject_1/ADL/01 -> файл видео внутри распакованного архива (имена папок могут отличаться пробелами)."""
    subj, kind, num = path.split("/")
    sn = subj.split("_")[1]
    for p in root.rglob("*.mp4"):
        parts = [re.sub(r"[\s_]", "", x).lower() for x in p.parts]
        if (f"subject{sn}" in parts and kind.lower() in parts
                and p.stem.lstrip("0") == num.lstrip("0")):
            return p
    return None


def clips(root, which):
    seg = defaultdict(list)
    for r in csv.DictReader(open(LABELS)):
        seg[r["path"]].append((float(r["start"]), float(r["end"]), int(r["label"])))
    out = []
    for path, s in sorted(seg.items()):
        s.sort()
        cls = next((CLASSES[l] for l in (1, 5, 3) if any(x[2] == l for x in s)), None)
        if cls is None:
            continue
        split = SPLIT[path.split("/")[0].split("_")[1]]
        if which != "all" and split != which:
            continue
        lab = {"fall": 1, "lie_down": 5, "sit_down": 3}[cls]
        start = next(x[0] for x in s if x[2] == lab)
        after = sum(e - b for b, e, l in s if b >= start and l in (2, 6))      # лежит после (fallen / lying)
        v = find_video(root, path)
        if v is None:
            print("нет видео:", path)
            continue
        out.append(dict(path=path, cls=cls, split=split, start=start, lying_after=round(after, 2), video=v))
    return out


def main():
    cfg_path, root, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    which = sys.argv[4] if len(sys.argv) > 4 else "dev"
    items = clips(root, which)
    links = out / "links" / which
    links.mkdir(parents=True, exist_ok=True)
    rec = out / "inputs" / which
    for it in items:
        name = f'{it["cls"]}__{it["path"].replace("/", "_")}'
        it["name"] = name
        link = links / f"{name}.mp4"
        if not link.is_symlink():
            link.symlink_to(it["video"].resolve())
    todo = [it for it in items if not (rec / f'{it["name"]}.time').exists()]
    if todo:
        part = out / "links_todo" / which
        if part.exists():
            for f in part.iterdir():
                f.unlink()
        part.mkdir(parents=True, exist_ok=True)
        for it in todo:
            (part / f'{it["name"]}.mp4').symlink_to(it["video"].resolve())
        print(f"запись: {len(todo)} роликов", flush=True)
        r = subprocess.run([sys.executable, str(PROJECT / "eval/record_inputs.py"), str(cfg_path), str(rec),
                            str(part), "oblique"], cwd=PROJECT, capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stderr[-2000:])

    cfg = load_config(cfg_path)
    rows = []
    for it in items:
        f = rec / f'{it["name"]}.inputs.jsonl'
        if not f.exists():
            continue
        _, events, chk, _, _ = report.run_clip(cfg, "gmdcsa", f, out / "report" / which)
        log = [json.loads(l) for l in open(out / "report" / which / "logs" / f'{it["name"]}.jsonl')]
        st = lambda s: next((r["t"] for r in log if any(p[2] == s for p in r["p"])), None)  # noqa: E731
        first_q = next((r["t"] for r in log if any(p[2] in ("FALL?", "FALL") for p in r["p"])), None)
        rows.append(dict(name=it["name"], cls=it["cls"], split=it["split"], start=it["start"],
                         lying_after=it["lying_after"], seen=int(any(r["p"] for r in log)),
                         fallq=int(first_q is not None), fall=int(bool(events)),
                         lying=int(st("LYING") is not None), check=len(chk),
                         delay="" if first_q is None else round(first_q - it["start"], 2)))
    with open(out / f"clips_{which}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    subprocess.run([sys.executable, str(PROJECT / "eval/probe_fall_signals.py"), str(cfg_path), str(rec),
                    str(out / f"signals_{which}.csv")], cwd=PROJECT)

    lines = [f"# GMDCSA-24 ({which}), конфиг `{cfg_path}`", "",
             "| Класс | Роликов | Человек найден | FALL? или FALL | Тревога FALL | LYING | CHECK |", "|---|---|---|---|---|---|---|"]
    for cls in ("fall", "lie_down", "sit_down"):
        rs = [r for r in rows if r["cls"] == cls]
        n = len(rs) or 1
        c = Counter()
        for r in rs:
            c.update(seen=r["seen"], fallq=r["fallq"], fall=r["fall"], lying=r["lying"], check=r["check"] > 0)
        lines.append(f"| {cls} | {len(rs)} | {c['seen']} | {c['fallq']} ({100 * c['fallq'] / n:.0f} %) | "
                     f"{c['fall']} | {c['lying']} | {c['check']} |")
    lines += ["", "Тревога FALL требует лежать 4 с; в GMDCSA-24 после падения обычно лежат 2–3 с, "
                  "поэтому главный столбец — «FALL? или FALL» (система поняла, что это быстрое падение)."]
    (out / f"summary_{which}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
