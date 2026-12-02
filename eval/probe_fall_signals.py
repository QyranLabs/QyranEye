"""Замер сигналов «упал или лёг сам» на записанных входах (без детектора).

Для каждого перехода «стоит -> лежит» (вызов FallMonitor._went_down_fast) пишет: класс ролика, время перехода,
скорость по точкам тела, долю кадров с точками, размер человека, скорость падения высоты и верха рамки
(в ростах/с), был ли MID («присел») перед «лежит».

    .venv/bin/python eval/probe_fall_signals.py config.yaml eval_results/syn_old/inputs/oblique out.csv
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT), str(PROJECT / "eval")]
import fall_logic as fl                             # noqa: E402
import report                                       # noqa: E402
from video_pipeline import load_config              # noqa: E402

HIST = defaultdict(list)                            # tid -> [(t, box, zone, есть_точки)]
ROWS, CUR = [], {}

_orig_update = fl.FallMonitor.update
_orig_fast = fl.FallMonitor._went_down_fast


def update(self, t, people, warp=None):
    self._kp_now = {p[0]: p[2] is not None for p in people}
    self._t_now = t
    vis = _orig_update(self, t, people, warp)
    for tr in vis:
        HIST[(id(self), tr.tid)].append((t, tuple(tr.box), tr.zone, self._kp_now.get(tr.tid, False)))
    return vis


def max_drop(seq, H, win=0.3):
    """Наибольшая скорость уменьшения величины (ростов/с) за окно ~win с."""
    best = 0.0
    for i, (t0, v0) in enumerate(seq):
        for t1, v1 in seq[i + 1:]:
            if t1 - t0 >= win - 0.02:
                if t1 - t0 <= win * 1.6:
                    best = max(best, (v0 - v1) / H / (t1 - t0))
                break
    return best


def went_down_fast(self, tr, up, down):
    fast, v = _orig_fast(self, tr, up, down)
    h = [x for x in HIST[(id(self), tr.tid)] if up - 1.0 <= x[0] <= down]
    H = max(1.0, sorted(tr.longs)[len(tr.longs) // 2]) if tr.longs else None
    size = max(tr.box[2] - tr.box[0], tr.box[3] - tr.box[1])
    up_box = next((x[1] for x in reversed(h) if x[0] <= up), tr.box)
    row = dict(CUR, up=round(up, 2), transition_s=round(down - up, 2), old_fast=int(fast),
               kp_speed="" if v is None else round(v, 2),
               kp_share=round(sum(x[3] for x in h) / len(h), 2) if h else 0,
               size_up=round(max(up_box[2] - up_box[0], up_box[3] - up_box[1])), size_down=round(size),
               mid_before=int(any(x[2] == fl.MID for x in h if up < x[0] < down)))
    if H:
        hs = [(x[0], x[1][3] - x[1][1]) for x in h]              # высота рамки
        tops = [(x[0], -x[1][1]) for x in h]                     # верх рамки (вниз = падение)
        row["h_drop"] = round(max_drop(hs, H), 2)
        row["top_drop"] = round(max_drop(tops, H), 2)
        row["h_ratio"] = round((tr.box[3] - tr.box[1]) / H, 2)
    ROWS.append(row)
    return fast, v


fl.FallMonitor.update = update
fl.FallMonitor._went_down_fast = went_down_fast


def main():
    cfg = load_config(Path(sys.argv[1]))
    inp, out = Path(sys.argv[2]), Path(sys.argv[3])
    tmp = out.parent / (out.stem + "_replay")
    for f in sorted(inp.glob("*.inputs.jsonl")):
        stem = f.name[:-len(".inputs.jsonl")]
        CUR.clear()
        CUR.update(clip=stem, cls=stem.split("__")[0] if "__" in stem else stem)
        HIST.clear()
        report.run_clip(cfg, "probe", f, tmp)
    keys = sorted({k for r in ROWS for k in r}, key=lambda k: (k not in ("cls", "clip"), k))
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(ROWS)
    print(f"{len(ROWS)} переходов -> {out}")


if __name__ == "__main__":
    main()
