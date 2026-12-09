"""Пачка синтетических роликов: 6 окружений × 5 = 30 роликов (18 падений + 12 других действий), движения —
записи актёров Mixamo. Blender в фоне, по одному.

    .venv/bin/python tools/blender_batch.py            # -> datasets/blender/videos/<view>/*.mp4 + labels.csv

Готовые ролики пропускает (можно прервать и продолжить). Останавливается, если батарея < --min_batt %
(на зарядке не останавливается), и ждёт, если macOS снижает частоту процессора из-за нагрева.
Разметка labels.csv — в формате fimi/labels.csv (set=tune), считается eval/fall_recall.py --labels ...
Это стенд, не проверка точности: цифры по 3D-роликам не выдавать за точность системы.
"""
import argparse, csv, json, re, subprocess, sys, time
from pathlib import Path

P = Path(__file__).resolve().parent.parent
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
ENVS = ["grass", "park", "asphalt", "snow", "dirt", "beach"]
CAMS = [(10, 60), (6, 45), (18, 45), (12, 90), (10, 50), (15, 60)]
# движения — записи актёров Mixamo (datasets/blender/mixamo/*.fbx): "Клип|держать_с|переход_с|повторов;..."
FALLS = ["Falling Back Death", "Falling Forward Death", "Dying", "Death From Right", "Knocked Down"]
OTHER = [("short_fall", "Falling Back Death|2|0.4|1;Getting Up|3|0.6|1"),
         ("sit", "Kneeling Down|0|0.4|1;Sitting Idle (1)|0|1.0|1"),
         ("pushups", "Idle To Push Up|0|0.4|1;Push Up|1|0.2|6"),
         ("squat", "Crouching|8|0.4|1"),
         ("squat", "Kneeling Down|10|0.4|1"),
         ("pushups", "Idle To Push Up|0|0.4|1;Push Up|1|0.2|5"),
         ("bag", "Picking Up|2|0.4|1"),
         ("sit", "Kneeling Down|0|0.4|1;Sitting Idle (1)|0|1.0|1"),
         ("short_fall", "Falling Back Death|2|0.4|1;Getting Up|3|0.6|1"),
         ("squat", "Crouching|8|0.4|1"),
         ("squat", "Kneeling Down|10|0.4|1"),
         ("pushups", "Idle To Push Up|0|0.4|1;Push Up|1|0.2|6")]
MIX = P / "datasets/blender/mixamo"


def battery():
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    m = re.search(r"(\d+)%", out)
    return int(m.group(1)) if m else 100, "AC Power" in out


def cpu_limit():
    out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout
    m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", out)
    return int(m.group(1)) if m else 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(P / "datasets/blender"))
    ap.add_argument("--min_batt", type=int, default=30)
    ap.add_argument("--pause", type=int, default=20, help="секунд отдыха между роликами")
    a = ap.parse_args()
    out = Path(a.out)
    jobs = []
    fi = oi = 0
    for i, env in enumerate(ENVS):
        for j in range(5):
            h, p = CAMS[(i + j) % len(CAMS)]
            view = "nadir" if p >= 80 else "oblique"
            if j < 3:
                clip = FALLS[fi % len(FALLS)]; fi += 1
                kind, spec, hold = "fall", f"{clip}|0|0.4|1", 11
            else:
                kind, spec = OTHER[oi]; oi += 1; hold = 0
            tag = spec.split("|")[0].lower().replace(" ", "")
            name = f"syn_{env}_{kind}_{tag}_{h}m{p}"
            jobs.append((out / "videos" / view / f"{name}.mp4", env, kind, spec, hold, h, p, 100 + 10 * i + j))
    for k, (vid, env, kind, spec, hold, h, p, seed) in enumerate(jobs, 1):
        if vid.exists() and vid.with_suffix(".json").exists():
            continue
        lvl, ac = battery()
        if not ac and lvl < a.min_batt:
            print(f"СТОП: батарея {lvl} % < {a.min_batt} %. Готово {k - 1} из {len(jobs)}; запустить снова на зарядке.")
            break
        while cpu_limit() < 80:
            print("перегрев: жду 2 мин"); time.sleep(120)
        t = time.time()
        r = subprocess.run([BLENDER, "-b", "-P", str(P / "tools/blender_scene.py"), "--", "--env", env,
                            "--walk", str(MIX / "Walking.fbx"), "--mocap", spec, "--kind", kind, "--hold", str(hold),
                            "--height", str(h), "--pitch", str(p), "--seed", str(seed), "--out", str(vid)],
                           capture_output=True, text=True)
        ok = vid.exists() and "SYN_DONE" in r.stdout
        print(f"[{k}/{len(jobs)}] {vid.name}: {'ok' if ok else 'ОШИБКА'} {time.time() - t:.0f} с, батарея {battery()[0]} %",
              flush=True)
        if not ok:
            print(r.stdout[-1500:], r.stderr[-1500:])
        time.sleep(a.pause)
    rows = []
    for js in sorted(out.glob("videos/*/*.json")):
        m = json.loads(js.read_text())
        rows.append(dict(video=m["video"], set="tune", person=m["seed"], view=m["view"], height_m=m["height_m"],
                         kind=m["kind"], start_s=m["start_s"], end_s=m["end_s"],
                         note=";".join(x for x in (m["note"], m["env"], f"pitch{int(m['pitch'])}") if x)))
    with open(out / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video", "set", "person", "view", "height_m", "kind", "start_s", "end_s", "note"])
        w.writeheader(); w.writerows(rows)
    print(f"разметка: {out / 'labels.csv'} ({len(rows)} строк)")


if __name__ == "__main__":
    main()
