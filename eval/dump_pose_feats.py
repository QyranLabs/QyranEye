"""Записать по кадрам, что система видит у каждого человека: рамка, точки тела, зона позы, состояние.

Для проверки «можно ли обучить классификатор стоит/лежит» на роликах Blender. Логику не меняет:
использует крючок on_frame из video_pipeline.process_video.

    .venv/bin/python eval/dump_pose_feats.py datasets/blender/videos/oblique --view oblique \
        --config eval_results/blender/config.yaml --out eval_results/blender/feats
Результат: <out>/<имя видео>.npz (одна строка на человека в кадре).
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P))
from ultralytics import YOLO  # noqa: E402

from video_pipeline import VIDEO_EXTS, load_config, process_video, resolve  # noqa: E402

ZONES = {None: -1, "UP": 0, "MID": 1, "DOWN": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--view", required=True, choices=["oblique", "nadir"])
    ap.add_argument("--config", default=str(P / "config.yaml"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    cfg.camera_view = a.view
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vid_dir = out / "_video"                       # размеченные видео не нужны — пишем во временную папку
    vid_dir.mkdir(exist_ok=True)
    model = YOLO(str(resolve(cfg, cfg.model)))
    src = Path(a.source)
    videos = sorted(p for p in src.iterdir() if p.suffix.lower() in VIDEO_EXTS) if src.is_dir() else [src]
    for v in videos:
        rows = []

        def on_frame(t, frame, people, warp, monitor, visible):
            h, w = frame.shape[:2]
            for tr in visible:
                kp = np.full((17, 3), np.nan, np.float32) if tr.kpts is None else np.asarray(tr.kpts, np.float32)
                base = float(np.median(tr.aspects)) if tr.aspects else np.nan
                rows.append(np.concatenate([[t, tr.tid, w, h, *tr.box, ZONES.get(tr.raw_zone, -1),
                                             ZONES.get(tr.zone, -1), base], kp.ravel()]))

        process_video(v, copy.copy(cfg), model, vid_dir, on_frame=on_frame)
        arr = np.array(rows, np.float32) if rows else np.zeros((0, 11 + 51), np.float32)
        np.savez_compressed(out / f"{v.stem}.npz", rows=arr, view=a.view)
        (vid_dir / f"{v.stem}_fall.mp4").unlink(missing_ok=True)
        print(f"  признаки: {len(arr)} строк -> {out / (v.stem + '.npz')}")


if __name__ == "__main__":
    main()
