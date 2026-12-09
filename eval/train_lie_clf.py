"""Проба: можно ли научить классификатор «лежит / не лежит» по рамке и точкам тела на роликах Blender.

Данные — eval/dump_pose_feats.py (eval_results/blender/feats/*.npz) + разметка datasets/blender/labels.csv.
Проверка честная: учим на 5 окружениях, проверяем на шестом (трава, парк, асфальт, снег, грунт, пляж),
и сравниваем с нынешним правилом системы (зона DOWN) на тех же кадрах. Логику системы не меняет.

    .venv/bin/python eval/train_lie_clf.py
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

P = Path(__file__).resolve().parent.parent
LIE, NOT, SKIP = 1, 0, -1
FALL_SETTLE_S = 2.0      # от начала падения до «уже лежит» — переходные кадры не размечаем
# COCO: 5,6 плечи, 11,12 бёдра, 15,16 щиколотки
SH, HP, AN = (5, 6), (11, 12), (15, 16)


def frame_label(kind, t, start, end):
    if t < start - 0.2:
        return NOT                                    # идёт к месту действия
    if kind == "fall":
        return LIE if t >= start + FALL_SETTLE_S else SKIP
    if kind == "short_fall":
        if start + FALL_SETTLE_S <= t <= end:
            return LIE
        return NOT if t > end + 3.5 else SKIP         # встаёт ~3 с
    if kind in ("sit", "squat"):
        return NOT if t >= start + 1.5 else SKIP      # сидит / на корточках — трудный «не лежит»
    return SKIP                                       # pushups (горизонтально, но не лежит), bag — не учим


def features(r):
    """r — строка npz: t, tid, W, H, x1, y1, x2, y2, raw_zone, zone, base_aspect, 17×3 точек."""
    x1, y1, x2, y2 = r[4:8]
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    s = max(w, h)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    kp = r[11:].reshape(17, 3).copy()
    ok = ~np.isnan(kp[:, 0]) & (np.nan_to_num(kp[:, 2]) > 0.3)
    xy = np.where(ok[:, None], (kp[:, :2] - [cx, cy]) / s, np.nan)
    aspect = w / h
    base = r[10]
    f = [aspect, aspect / base if base and not math.isnan(base) else np.nan, ok.mean()]

    def mid(ix):
        p = xy[list(ix)]
        return np.nanmean(p, axis=0) if not np.isnan(p).all() else np.array([np.nan, np.nan])

    sh, hp, an = mid(SH), mid(HP), mid(AN)
    for a, b in ((sh, hp), (hp, an), (sh, an)):       # туловище, ноги, всё тело: угол от вертикали и длина
        d = b - a
        f += [math.degrees(math.atan2(abs(d[0]), d[1])) if not np.isnan(d).any() else np.nan,
              float(np.hypot(*d)) if not np.isnan(d).any() else np.nan]
    return np.concatenate([f, xy.ravel()])


def load(feats_dir, labels):
    X, y, env, rule, rule_s, kind, vid = [], [], [], [], [], [], []
    for row in labels:
        f = feats_dir / (Path(row["video"]).stem + ".npz")
        if not f.exists():
            continue
        d = np.load(f)
        R = d["rows"]
        if not len(R):
            continue
        start, end = float(row["start_s"]), float(row["end_s"])
        # актёр — тот, кого камера держит в центре, когда действие уже идёт (прохожие — в стороне)
        t_mid = start + 3.0
        near = R[np.abs(R[:, 0] - t_mid) < 0.5]
        if not len(near):
            continue
        cx = (near[:, 4] + near[:, 6]) / 2 - near[:, 2] / 2
        cy = (near[:, 5] + near[:, 7]) / 2 - near[:, 3] / 2
        actor = near[np.argmin(np.hypot(cx, cy)), 1]
        e = row["note"].split(";")[1]
        for r in R:
            if r[1] == actor:
                lab = frame_label(row["kind"], r[0], start, end)
            else:
                lab = NOT                              # прохожие всё время идут
            if lab == SKIP:
                continue
            X.append(features(r)); y.append(lab); env.append(e)
            rule.append(r[8] == 2); rule_s.append(r[9] == 2)
            kind.append(row["kind"] if r[1] == actor else "walker"); vid.append(row["video"])
    return (np.array(X), np.array(y), np.array(env), np.array(rule), np.array(rule_s), np.array(kind),
            np.array(vid))


def rates(pred, y, kind):
    lie = y == LIE
    out = dict(lie=pred[lie].mean() if lie.any() else np.nan)
    for k in ("walker", "fall", "short_fall", "sit", "squat"):
        m = (kind == k) & ~lie
        if m.any():
            out["no_" + k] = pred[m].mean()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default=str(P / "eval_results/blender/feats"))
    ap.add_argument("--labels", default=str(P / "datasets/blender/labels.csv"))
    ap.add_argument("--view", default="oblique", choices=["oblique", "nadir"])
    a = ap.parse_args()
    labels = [r for r in csv.DictReader(open(a.labels)) if r["view"] == a.view]
    X, y, env, rule, rule_s, kind, vid = load(Path(a.feats), labels)
    if a.view == "nadir":
        X = X[:, :3]                                   # сверху точки тела не считаются — только рамка
    print(f"ракурс {a.view}: кадров {len(y)} (лежит {int((y == LIE).sum())}), роликов {len(set(vid))}")
    pred = np.zeros(len(y), bool)
    for e in sorted(set(env)):
        te = env == e
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                             l2_regularization=1.0, class_weight="balanced", random_state=0)
        clf.fit(X[~te], y[~te])
        pred[te] = clf.predict(X[te]) == LIE
    cols = ["lie", "no_walker", "no_fall", "no_short_fall", "no_sit", "no_squat"]
    names = dict(lie="лежит → «лежит»", no_walker="прохожие → «лежит»", no_fall="до падения → «лежит»",
                 no_short_fall="short_fall стоя → «лежит»", no_sit="сидит → «лежит»", no_squat="корточки → «лежит»")
    res = {"правило (зона кадра)": rates(rule, y, kind), "правило (сглаж. зона)": rates(rule_s, y, kind),
           "классификатор (чужое окружение)": rates(pred, y, kind)}
    print(f"{'':34s}" + "".join(f"{k:>34s}" for k in res))
    for c in cols:
        print(f"{names[c]:34s}" + "".join(f"{(100 * v[c] if c in v else float('nan')):33.0f}%" for v in res.values()))
    print("\nпо окружениям: доля кадров «лежит», которые классификатор назвал «лежит» / правило (сглаж.)")
    for e in sorted(set(env)):
        m = (env == e) & (y == LIE)
        if m.any():
            print(f"  {e:8s} {100 * pred[m].mean():5.0f}% / {100 * rule_s[m].mean():5.0f}%   (кадров {m.sum()})")
    by_vid = defaultdict(list)
    for v, p, yy, rs in zip(vid, pred, y, rule_s):
        if yy == LIE:
            by_vid[v].append((p, rs))
    print("\nпо роликам с лежанием (классификатор / правило):")
    for v, xs in sorted(by_vid.items()):
        xs = np.array(xs)
        print(f"  {v:52s} {100 * xs[:, 0].mean():4.0f}% / {100 * xs[:, 1].mean():4.0f}%")


if __name__ == "__main__":
    main()
