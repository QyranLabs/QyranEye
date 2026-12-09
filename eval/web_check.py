"""Набор web: 17 коротких клипов из интернета (YouTube — уличные камеры/звонки, Pexels — дрон сверху).

Это НЕ съёмка с дрона на 5–20 м: под углом — камеры 1.5–5 м, сверху — стоковые клипы с дрона.
Набор только для измерения (пороги по нему не подбираются). Ожидания записаны до первого прогона
(8.12.2026) в eval/sets/web.csv:
  alarm — ждём тревогу FALL;  fallq — ждём хотя бы FALL?;  fallq_no_alarm — FALL?, но без тревоги (встал);
  not_silent — хоть что-то (FALL?, FALL или CHECK);  no_alarm — тревоги FALL быть не должно;  any — без ожидания.

    .venv/bin/python eval/web_check.py --get       # скачать и нарезать (yt-dlp из .venv, ffmpeg), ~0.9 ГБ
    .venv/bin/python eval/web_check.py --record    # записать входы логики (детектор, ~10 мин)
    .venv/bin/python eval/web_check.py [--set ключ=значение ...] [--md файл]   # прогнать логику, секунды
"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT), str(PROJECT / "eval")]
import report                                       # noqa: E402
from video_pipeline import load_config              # noqa: E402

SET = PROJECT / "eval/sets/web.csv"
CLIPS = PROJECT / "datasets/web_clips"
INPUTS = PROJECT / "eval_results/inputs_web"


def rows():
    return list(csv.DictReader(open(SET)))


def get():
    raw = PROJECT / "datasets/web_raw"
    raw.mkdir(parents=True, exist_ok=True)
    for r in rows():
        out = CLIPS / r["view"] / f'{r["clip"]}.mp4'
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        url = r["url"]
        if "youtube.com" in url:
            vid = url.split("v=")[1]
            src = raw / f"{vid}.mp4"
            if not src.exists():
                subprocess.run([str(PROJECT / ".venv/bin/yt-dlp"), "-q", "--no-playlist", "-f",
                                "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080][ext=mp4]/b",
                                "--merge-output-format", "mp4", "-o", str(src), url], check=True)
        else:
            src = raw / Path(url).name
            if not src.exists():
                subprocess.run(["curl", "-sSL", "-A", "Mozilla/5.0", "-o", str(src), url], check=True)
        cut = ["-ss", r["from_s"], "-to", r["to_s"]] if r["from_s"] else []
        subprocess.run(["ffmpeg", "-v", "error", "-y", *cut, "-i", str(src), "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "20", "-r", "30", "-an", str(out)], check=True)
        print("готово:", out.relative_to(PROJECT))


def record(cfg):
    for view in ("oblique", "nadir"):
        subprocess.run([sys.executable, str(PROJECT / "eval/record_inputs.py"), cfg, str(INPUTS / view),
                        str(CLIPS / view), view], cwd=PROJECT, check=True)


def check(outcome, expect):
    fallq, alarm, check_ = outcome
    return {"alarm": alarm, "fallq": fallq or alarm, "fallq_no_alarm": fallq and not alarm,
            "not_silent": fallq or alarm or check_, "no_alarm": not alarm, "any": None}[expect]


def ice(cfg, tmp):
    """Ролик с ~29 падениями на льду (eval/sets/web_ice.csv): падение «отмечено», если FALL?/FALL начался
    за 2 с до — 3 с после размеченного момента. Остальные начала FALL? — лишние."""
    f = INPUTS / "oblique/ice_falls_compilation.inputs.jsonl"
    if not f.exists():
        return []
    _, events, checks, _, _ = report.run_clip(cfg, "web", f, tmp)
    prev, starts = {}, []
    for x in map(json.loads, open(tmp / "logs/ice_falls_compilation.jsonl")):
        for p in x["p"]:
            if p[2] in ("FALL?", "FALL") and prev.get(p[0]) not in ("FALL?", "FALL"):
                starts.append(x["t"])
            prev[p[0]] = p[2]
    labels = list(csv.DictReader(open(PROJECT / "eval/sets/web_ice.csv")))
    hit = [any(float(r["fall_s"]) - 2 <= t <= float(r["fall_s"]) + 3 for t in starts) for r in labels]
    extra = [t for t in starts if not any(float(r["fall_s"]) - 2 <= t <= float(r["fall_s"]) + 3 for r in labels)]
    long_ = [h for h, r in zip(hit, labels) if float(r["down_s"]) >= 3]
    return ["", f"Падения на льду (уличная камера, {len(labels)} падений, почти все лежат 1–4 с): "
                f"отмечено FALL?/FALL {sum(hit)} из {len(labels)}; из лежавших ≥ 3 с — {sum(long_)} из {len(long_)}; "
                f"лишних начал FALL? {len(extra)} ({', '.join(f'{t:.0f}' for t in extra)}); "
                f"тревог FALL {len(events)}; CHECK {len(checks)}."]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--get", action="store_true")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--set", action="append", default=[], help="ключ=значение поверх конфига")
    ap.add_argument("--md", help="сохранить таблицу в файл")
    a = ap.parse_args()
    if a.get:
        return get()
    if a.record:
        return record(a.config)
    cfg = load_config(PROJECT / a.config)
    for kv in a.set:
        k, v = kv.split("=", 1)
        setattr(cfg, k, type(getattr(cfg, k))(v) if hasattr(cfg, k) and not isinstance(getattr(cfg, k), bool)
                else {"true": True, "false": False}.get(v.lower(), v))
    tmp = Path(tempfile.mkdtemp())
    lines = ["| Клип | Ракурс | Что было | Ждали | FALL? с | Тревога FALL с | CHECK | Итог |", "|---|---|---|---|---|---|---|---|"]
    ok = bad = 0
    for r in rows():
        f = INPUTS / r["view"] / f'{r["clip"]}.inputs.jsonl'
        if not f.exists():
            lines.append(f'| {r["clip"]} | {r["view"]} | {r["kind"]} | {r["expect"]} | — | — | — | нет записи |')
            continue
        _, events, checks, _, _ = report.run_clip(cfg, "web", f, tmp)
        log = [json.loads(x) for x in open(tmp / "logs" / f'{r["clip"]}.jsonl')]
        fq = next((x["t"] for x in log if any(p[2] in ("FALL?", "FALL") for p in x["p"])), None)
        res = check((fq is not None, bool(events), bool(checks)), r["expect"])
        al = " ".join(f'{e["alarm_s"]:.1f}' for e in events)
        ok += res is True
        bad += res is False
        lines.append(f'| {r["clip"]} | {r["view"]} | {r["kind"]} | {r["expect"]} | '
                     f'{"" if fq is None else f"{fq:.1f}"} | {al} | '
                     f'{len(checks)} | {"—" if res is None else "ДА" if res else "НЕТ"} |')
    lines += ["", f"Совпало с ожиданием: {ok} из {ok + bad} (без «any»)."]
    lines += ice(cfg, tmp)
    text = "\n".join(lines)
    print(text)
    if a.md:
        Path(a.md).write_text(text + "\n")


if __name__ == "__main__":
    main()
