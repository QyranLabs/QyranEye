"""Быстро прогнать ТЕКУЩУЮ логику (fall_logic.py) по признакам, записанным eval/dump_pose_feats.py, без детектора.

Сдвиг камеры не записан (warp=None) — скорость чуть менее точна, чем в main.py. Для «что если» по порогам:
    .venv/bin/python eval/replay_feats.py --config eval_results/blender/config.yaml --out eval_results/blender/replay \
        --set mid_fall=true
    .venv/bin/python eval/fall_recall.py --labels datasets/blender/labels.csv --events eval_results/blender/replay \
        --videos datasets/blender/videos
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P))
from fall_logic import FallMonitor  # noqa: E402
from video_pipeline import load_config, write_checks_csv, write_csv  # noqa: E402

FPS, STRIDE = 30.0, 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default=str(P / "eval_results/blender/feats"))
    ap.add_argument("--config", default=str(P / "config.yaml"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[], help="ключ=значение поверх config")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(a.feats).glob("*.npz")):
        d = np.load(f)
        R, view = d["rows"], str(d["view"])
        cfg = load_config(a.config)
        cfg.camera_view = view
        for kv in a.set:
            k, v = kv.split("=", 1)
            setattr(cfg, k, yaml.safe_load(v))
        size = (int(R[0, 2]), int(R[0, 3])) if len(R) else (1920, 1080)
        mon = FallMonitor(cfg, FPS / STRIDE, size)
        ts = np.unique(R[:, 0]) if len(R) else []
        n_frames = int(round(max(ts, default=0) * FPS / STRIDE)) + 1
        by_t = {round(float(t) * FPS / STRIDE): R[R[:, 0] == t] for t in ts}
        for i in range(n_frames):                       # кадры без людей тоже идут — для «пропал»
            t = i * STRIDE / FPS
            people = []
            for r in by_t.get(i, []):
                kp = r[11:].reshape(17, 3)
                people.append((int(r[1]), tuple(float(x) for x in r[4:8]), None if np.isnan(kp).all() else kp))
            mon.update(t, people, None)
        write_csv(out / f"{f.stem}_events.csv", f.stem + ".mp4", mon.events, FPS, 1.0, mon.view, size)
        write_checks_csv(out / f"{f.stem}_checks.csv", f.stem + ".mp4", mon.checks, 1.0, size)


if __name__ == "__main__":
    main()
