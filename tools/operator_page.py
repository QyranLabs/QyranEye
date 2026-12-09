"""Экран оператора: одна HTML-страница со всеми тревогами FALL и сигналами CHECK из results/.

    .venv/bin/python tools/operator_page.py                 # results/ -> results/operator.html
    .venv/bin/python tools/operator_page.py --results results --videos fimi/videos

Для каждой тревоги: видео и время, кадр «до падения» и «в момент тревоги» (человек в красной рамке и увеличенный),
кнопка «смотреть с этого места» (открывает размеченное видео <имя>_fall.mp4 за 3 с до падения).
Картинки берутся из размеченного видео и встраиваются в страницу (её можно переслать одним файлом;
кнопка видео работает, только если страница лежит рядом с видео в results/).
Рамки в CSV — в пикселях исходного видео. Его размер берётся из столбцов src_w/src_h (новые прогоны main.py),
иначе из самого исходника (--videos); если нет ни того, ни другого — масштаб 1 и предупреждение.
"""
import argparse
import base64
import csv
import html
import sys
from pathlib import Path

import cv2

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
from video_pipeline import load_config      # noqa: E402

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".m4v")


def find_source(name, dirs):
    for d in dirs:
        d = Path(d)
        if d.is_dir():
            hit = next((p for p in d.rglob(name) if p.is_file()), None)
            if hit:
                return hit
    return None


def frame_at(cap, t):
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
    ok, img = cap.read()
    return img if ok else None


def jpg(img, width):
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode() if ok else ""


def pictures(cap, t, box, color=None):
    """Весь кадр (с рамкой, если задан цвет) + увеличенное место вокруг человека."""
    img = frame_at(cap, t)
    if img is None:
        return "", ""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    full = img.copy()
    if color is not None:
        cv2.rectangle(full, (x1, y1), (x2, y2), color, max(2, W // 400))
    # вырезка: человек + запас, не меньше 160 точек, квадратная
    cx, cy, side = (x1 + x2) / 2, (y1 + y2) / 2, max(160, 2.2 * max(x2 - x1, y2 - y1))
    a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    c, d = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
    crop = img[b:d, a:c]
    return jpg(full, 480), (jpg(cv2.resize(crop, (320, round(320 * crop.shape[0] / max(1, crop.shape[1])))), 320)
                            if crop.size else "")


def load_rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8"))) if path.exists() else []


def main():
    ap = argparse.ArgumentParser(description="Экран оператора: тревоги и CHECK с картинками")
    ap.add_argument("--results", default=str(PROJECT / "results"))
    ap.add_argument("--videos", action="append", default=[], help="где искать исходные видео (можно несколько)")
    ap.add_argument("--config", default=str(PROJECT / "config.yaml"))
    ap.add_argument("--out", help="куда сохранить (по умолчанию <results>/operator.html)")
    a = ap.parse_args()
    res = Path(a.results)
    out = Path(a.out) if a.out else res / "operator.html"
    max_h = load_config(a.config).max_height
    dirs = a.videos or [str(PROJECT / "fimi/videos")]

    items = []
    for ev_csv in sorted(res.glob("*_events.csv")):
        stem = ev_csv.name[:-len("_events.csv")]
        marked = res / f"{stem}_fall.mp4"
        alarms = [dict(r, kind="FALL") for r in load_rows(ev_csv)]
        checks = [dict(r, kind="CHECK") for r in load_rows(res / f"{stem}_checks.csv")]
        if not (alarms or checks):
            continue
        if not marked.exists():
            print(f"! нет {marked.name} — {stem} пропущен")
            continue
        cap = cv2.VideoCapture(str(marked))
        mw, mh = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        name = (alarms or checks)[0]["video"]
        src_w = (alarms or checks)[0].get("src_w")
        src = None if src_w else find_source(name, dirs)
        if src_w:                # размер исходника записан в CSV (новые прогоны main.py)
            k = mw / float(src_w)
        elif src is not None:
            s = cv2.VideoCapture(str(src))
            k = mw / max(1.0, s.get(cv2.CAP_PROP_FRAME_WIDTH))
            s.release()
        else:
            k = 1.0              # без исходника: если видео уменьшали, короткая сторона = max_height
            if abs(min(mw, mh) - max_h) <= 2:
                print(f"! {name}: исходник не найден, масштаб рамок неизвестен (видео могли уменьшить) — рамки могут сместиться")
        for r in alarms + checks:
            box = [float(r[c]) * k for c in ("x1", "y1", "x2", "y2")]
            if r["kind"] == "FALL":
                t, t0 = float(r["alarm_s"]), float(r["fall_start_s"])
                before = pictures(cap, t0 - 0.5, box)         # без рамки: стоял он, возможно, в другом месте
                now = pictures(cap, t, box, (0, 0, 255))
                info = [f"упал в {r['fall_start_time']}", f"тревога в {r['alarm_time']}"]
                if r.get("transition_s"):
                    info.append(f"переход {r['transition_s']} с")
                if r.get("fall_speed"):
                    info.append(f"скорость падения {r['fall_speed']} роста/с")
                if r.get("recovered_s"):
                    info.append(f"<b>встал в {float(r['recovered_s']):.1f} с</b>")
            else:
                t = t0 = float(r["check_s"])
                before, now = None, pictures(cap, t, box, (0, 200, 255))
                what = {"partly": "быстро упал, дальше виден урывками", "lost": "быстро упал и пропал из виду",
                        "nadir": "сверху: быстро лёг или упал — не различить"}
                info = [f"{what.get(r.get('reason'), 'лежит без движения')}, сигнал в {r['check_time']}",
                        f"состояние {r['state']}"]
            items.append(dict(kind=r["kind"], video=name, marked=marked.name, t=t, t0=t0, tid=r["track_id"],
                              before=before, now=now, info=info))
        cap.release()

    items.sort(key=lambda i: (i["kind"] != "FALL", i["video"], i["t"]))
    n_fall = sum(i["kind"] == "FALL" for i in items)
    cards = []
    for n, i in enumerate(items, 1):
        pics = ""
        if i["before"]:
            pics += f'<figure><img src="{i["before"][0]}"><figcaption>до падения</figcaption></figure>'
        pics += (f'<figure><img src="{i["now"][0]}"><figcaption>{"в момент тревоги" if i["kind"] == "FALL" else "сейчас"}'
                 f'</figcaption></figure>')
        if i["now"][1]:
            pics += f'<figure><img class="zoom" src="{i["now"][1]}"><figcaption>крупно</figcaption></figure>'
        start = max(0.0, i["t0"] - 3)
        cards.append(f"""
<section class="card {i['kind'].lower()}">
  <header><span class="tag">{'ТРЕВОГА' if i['kind'] == 'FALL' else 'ПРОВЕРИТЬ'}</span>
    <b>{n}. {html.escape(i['video'])}</b> · человек #{html.escape(str(i['tid']))} · {i['t']:.1f} с</header>
  <p>{' · '.join(i['info'])}</p>
  <div class="pics">{pics}</div>
  <p><a href="{html.escape(i['marked'])}#t={start:.1f}" target="_blank">▶ смотреть видео с {start:.1f} с</a>
     <span class="gps">GPS: нет данных телеметрии</span></p>
</section>""")
    page = f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><title>QyranEye — тревоги</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{{font:15px/1.4 system-ui,sans-serif;margin:0 auto;max-width:1100px;padding:16px;background:#f4f5f7;color:#1d2330}}
h1{{font-size:22px;margin:0 0 4px}} .sum{{color:#555;margin:0 0 16px}}
.card{{background:#fff;border-radius:10px;padding:12px 14px;margin:0 0 14px;border-left:6px solid #d33}}
.card.check{{border-left-color:#e6a100}}
.tag{{display:inline-block;font-size:12px;font-weight:700;color:#fff;background:#d33;border-radius:4px;padding:1px 6px;margin-right:6px}}
.check .tag{{background:#e6a100}}
.pics{{display:flex;gap:10px;flex-wrap:wrap;align-items:flex-start}} figure{{margin:0;flex:1 1 260px;max-width:420px}} figure:has(.zoom){{flex:0 0 220px}} img{{max-width:100%;border-radius:6px;display:block}}
img.zoom{{width:220px}} figcaption{{font-size:12px;color:#666}} a{{color:#0b5bd3}} .gps{{color:#999;margin-left:14px;font-size:13px}}
</style></head><body>
<h1>QyranEye — тревоги для оператора</h1>
<p class="sum">Тревог FALL: {n_fall} · сигналов CHECK «проверить» (причина — в карточке): {len(items) - n_fall} · папка {html.escape(res.name)}/.
Решение всегда за человеком: система подсказывает, куда смотреть.</p>
{''.join(cards) or '<p>Тревог нет.</p>'}
</body></html>"""
    out.write_text(page, encoding="utf-8")
    print(f"{n_fall} тревог, {len(items) - n_fall} CHECK -> {out}")


if __name__ == "__main__":
    main()
