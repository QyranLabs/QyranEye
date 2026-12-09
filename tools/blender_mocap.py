"""Перенос анимаций Mixamo (FBX, Without Skin) на человека MPFB со скелетом mixamo.

Покой у Mixamo — T-поза, у MPFB — A-поза, поэтому переносится не поворот кости, а её НАПРАВЛЕНИЕ в пространстве:
кость цели смотрит туда же, куда кость источника в этом кадре. Корень (Hips) — положение, масштаб по высоте таза.

    clip = load_clip("datasets/blender/mixamo/Falling Back Death.fbx")   # читается один раз, объекты удаляются
    frames = retarget(clip, target_arm)       # [(q по костям, позиция таза в осях скелета цели), ...]
"""
import math
import re

import bpy
from mathutils import Matrix, Quaternion, Vector

PREFIX = re.compile(r"^mixamorig\d*:")
Y = Vector((0, 1, 0))


def _short(name):
    return PREFIX.sub("", name)


def _basis(up, left):
    up = up.normalized(); fwd = up.cross(left).normalized(); left = fwd.cross(up).normalized()
    return Matrix((left, fwd, up)).transposed()           # столбцы: лево, вперёд/назад, вверх


def load_clip(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(path), automatic_bone_orientation=False, ignore_leaf_bones=True)
    new = [o for o in bpy.data.objects if o not in before]
    arm = next(o for o in new if o.type == "ARMATURE")
    act = arm.animation_data.action
    f0, f1 = (int(round(x)) for x in act.frame_range)
    fps = bpy.context.scene.render.fps
    src_fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base
    names = {_short(b.name): b.name for b in arm.data.bones}
    mw = arm.matrix_world
    rest = {k: (mw @ arm.data.bones[n].matrix_local) for k, n in names.items()}
    up = rest["Head"].translation - rest["Hips"].translation
    left = rest["LeftUpLeg"].translation - rest["RightUpLeg"].translation
    M = _basis(up, left)
    floor = min(rest[k].translation.z for k in ("LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot") if k in rest)
    origin = rest["Hips"].translation.copy(); origin.z = floor
    hip_h = (M.inverted() @ (rest["LeftUpLeg"].translation - origin)).z
    rest_rot = {k: (M.inverted().to_quaternion() @ m.to_quaternion()) for k, m in rest.items()}
    frames = []
    sc = bpy.context.scene
    for f in range(f0, f1 + 1):
        sc.frame_set(f)
        rots, hips = {}, None
        for k, n in names.items():
            pm = mw @ arm.pose.bones[n].matrix
            rots[k] = M.inverted().to_quaternion() @ pm.to_quaternion()
            if k == "Hips":
                hips = M.inverted() @ (pm.translation - origin)
        frames.append((rots, hips))
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    for a in list(bpy.data.actions):
        if a.users == 0:
            bpy.data.actions.remove(a)
    return dict(frames=frames, rest=rest_rot, hip_h=hip_h, fps=src_fps or fps, path=str(path))


def retarget(clip, arm, in_place=False):
    """-> список кадров: (dict кость -> локальный кватернион, вектор смещения таза в локальных осях кости Hips).
    Оси «канона»: лево = +X, вперёд = -Y (как у MPFB), вверх = +Z; цель в покое смотрит туда же."""
    bones = arm.data.bones
    tb = {_short(b.name): b for b in bones}
    up = tb["Head"].head_local - tb["Hips"].head_local
    left = tb["LeftUpLeg"].head_local - tb["RightUpLeg"].head_local
    Mt = _basis(up, left)
    Mt_q = Mt.to_quaternion()
    t_hip = (Mt.inverted() @ tb["LeftUpLeg"].head_local).z - min(
        (Mt.inverted() @ tb[k].head_local).z for k in ("LeftFoot", "RightFoot"))
    scale = t_hip / max(clip["hip_h"], 1e-6)
    common = [k for k in tb if k in clip["rest"]]
    order = sorted(common, key=lambda k: len(tb[k].parent_recursive))
    # выравнивание покоя: в каноне поворот, который переводит направление кости цели в направление кости источника
    trest = {k: Mt_q.inverted() @ tb[k].matrix_local.to_quaternion() for k in common}
    align = {}
    for k in common:
        dt = trest[k] @ Y; ds = clip["rest"][k] @ Y
        align[k] = dt.rotation_difference(ds)
    hips_rest_head = tb["Hips"].head_local
    out = []
    first = clip["frames"][0][1]
    for rots, hips in clip["frames"]:
        want = {}                                   # желаемый поворот кости в пространстве скелета цели
        for k in common:
            q = rots[k] @ clip["rest"][k].inverted() @ align[k] @ trest[k]
            want[k] = Mt_q @ q
        local = {}
        for k in order:
            b = tb[k]
            bl = b.matrix_local.to_quaternion()
            if b.parent is not None and _short(b.parent.name) in want:
                pk = _short(b.parent.name)
                frame = want[pk] @ b.parent.matrix_local.to_quaternion().inverted() @ bl
            else:
                frame = bl
            local[k] = frame.inverted() @ want[k]
        h = Vector(hips) * scale
        if in_place:
            h.x, h.y = first.x * scale, first.y * scale
        head = Mt @ h
        loc = bones[tb["Hips"].name].matrix_local.to_quaternion().inverted() @ (head - hips_rest_head)
        out.append((local, loc, h.copy()))           # h: положение таза в каноне (на месте, если in_place)
    return dict(frames=out, fps=clip["fps"], names={k: tb[k].name for k in common})


def hip_height_track(rt):
    """Высота таза (в каноне, м) по кадрам — чтобы найти начало падения."""
    return [p.z for _, _, p in rt["frames"]]


def fall_onset(rt, frac=0.9, from_frame=0):
    hs = hip_height_track(rt)
    h0 = max(hs[from_frame:from_frame + 5] or hs[:1])
    for i in range(from_frame, len(hs)):
        if hs[i] < frac * h0:
            # откатиться к началу снижения
            j = i
            while j > from_frame and hs[j - 1] > hs[j] + 2e-3 * h0:     # назад, пока таз ещё опускался
                j -= 1
            return j
    return None


def _pose_at(rt, t):
    fr = rt["frames"]
    i = min(len(fr) - 1, max(0, int(round(t * rt["fps"]))))
    return fr[i]


def _blend(a, b, k):
    la, lb = a[0], b[0]
    q = {n: la[n].slerp(lb.get(n, la[n]), k) for n in la}
    return q, a[1].lerp(b[1], k), a[2].lerp(b[2], k)


def bake_sequence(person, walk_rt, act_rt, fps, heading, t_walk, hold_s, speed=1.3, xfade=0.4, stand_s=0.0):
    """Идёт t_walk с к точке (0,0) (ходьба Mixamo на месте + перенос объекта), стоит stand_s, плавный переход
    xfade с, проигрывает действие, держит последний кадр hold_s с. -> dict(start_s, onset_s, frames)."""
    arm = person["arm"]
    n_act = len(act_rt["frames"]) / act_rt["fps"]
    t_act = t_walk + stand_s + xfade
    T = t_act + n_act + hold_s
    frames = int(T * fps)
    names = act_rt["names"]
    first_act = act_rt["frames"][0]
    walk_len = len(walk_rt["frames"]) / walk_rt["fps"]
    qh = Quaternion((0, 0, 1), heading + math.pi / 2)
    fwd = Vector((math.cos(heading), math.sin(heading), 0))
    for f in range(1, frames + 1):
        t = (f - 1) / fps
        if t < t_walk:
            pose = _pose_at(walk_rt, t % walk_len)
        elif t < t_act - xfade:
            pose = _pose_at(walk_rt, t_walk % walk_len)
        elif t < t_act:
            pose = _blend(_pose_at(walk_rt, t_walk % walk_len), first_act, (t - (t_act - xfade)) / xfade)
        else:
            pose = _pose_at(act_rt, min(t - t_act, n_act - 1 / act_rt["fps"]))
        d = speed * max(0.0, t_walk - t)
        arm.rotation_quaternion = qh
        arm.location = -fwd * d
        arm.keyframe_insert("rotation_quaternion", frame=f)
        arm.keyframe_insert("location", frame=f)
        local, loc = pose[0], pose[1]
        for pb in arm.pose.bones:
            k = _short(pb.name)
            pb.rotation_quaternion = local.get(k, Quaternion())
            pb.keyframe_insert("rotation_quaternion", frame=f)
            if k == "Hips":
                pb.location = loc
                pb.keyframe_insert("location", frame=f)
    on = fall_onset(act_rt)
    return dict(start_s=round(t_act, 2), onset_s=round(t_act + on / act_rt["fps"], 2) if on is not None else None,
                frames=frames, act_len=round(n_act, 2))


def bake_walker(person, walk_rt, fps, frames, rng):
    """Прохожий: ходьба Mixamo на месте + перенос по прямой мимо актёра (4–12 м)."""
    arm = person["arm"]
    h = rng.uniform(0, 2 * math.pi); off = rng.choice([-1, 1]) * rng.uniform(4, 12); sp = rng.uniform(1.1, 1.4)
    T = frames / fps; ph = rng.uniform(0, 1)
    walk_len = len(walk_rt["frames"]) / walk_rt["fps"]
    qh = Quaternion((0, 0, 1), h + math.pi / 2)
    for f in range(1, frames + 1):
        t = (f - 1) / fps
        s_ = sp * (t - T / 2)
        arm.location = (s_ * math.cos(h) - off * math.sin(h), s_ * math.sin(h) + off * math.cos(h), 0)
        arm.rotation_quaternion = qh
        arm.keyframe_insert("location", frame=f); arm.keyframe_insert("rotation_quaternion", frame=f)
        local, loc, _ = _pose_at(walk_rt, (t + ph) % walk_len)
        for pb in arm.pose.bones:
            k = _short(pb.name)
            pb.rotation_quaternion = local.get(k, Quaternion())
            pb.keyframe_insert("rotation_quaternion", frame=f)
            if k == "Hips":
                pb.location = loc; pb.keyframe_insert("location", frame=f)


def bake_chain(person, walk_rt, chain, fps, heading, t_walk, stand_s=0.0, speed=1.3):
    """Подход шагом, затем цепочка клипов chain = [(rt, hold_s, xfade_s, repeat), ...]: между клипами плавный
    переход xfade_s, смещение таза склеивается (человек не «прыгает»). -> dict(segments=[(start_s, end_s)], frames)."""
    arm = person["arm"]
    qh = Quaternion((0, 0, 1), heading + math.pi / 2)
    fwd = Vector((math.cos(heading), math.sin(heading), 0))
    walk_len = len(walk_rt["frames"]) / walk_rt["fps"]
    # расписание: список (t0, t1, функция позы от t, смещение объекта в каноне)
    plan = []
    t = t_walk + stand_s
    prev_end = _pose_at(walk_rt, t_walk % walk_len)
    off = Vector((0, 0, 0))
    segs = []
    for rt, hold, xf, rep in chain:
        n = len(rt["frames"]) / rt["fps"]
        first = rt["frames"][0]
        off_prev = off.copy()
        off = off + Vector((prev_end[2].x - first[2].x, prev_end[2].y - first[2].y, 0))
        plan.append((t, t + xf, "x", (prev_end, first, off_prev), off.copy()))
        t += xf
        seg0 = t
        for _ in range(rep):
            plan.append((t, t + n, "c", rt, off.copy()))
            t += n
        last = rt["frames"][-1]
        if hold > 0:
            plan.append((t, t + hold, "h", last, off.copy()))
            t += hold
        segs.append((round(seg0, 2), round(t - hold, 2), round(t, 2)))
        prev_end = last
    T = t
    frames = int(T * fps) + 1
    for f in range(1, frames + 1):
        tt = (f - 1) / fps
        o = Vector((0, 0, 0))
        if tt < t_walk + stand_s:
            pose = _pose_at(walk_rt, min(tt, t_walk) % walk_len)
        else:
            for t0, t1, kind, data, of in plan:
                if tt < t1 or (t0, t1) == plan[-1][:2]:
                    o = of
                    if kind == "x":
                        k = min(1.0, (tt - t0) / max(t1 - t0, 1e-6))
                        pose = _blend(data[0], data[1], k)
                        o = data[2].lerp(of, k)
                    elif kind == "c":
                        pose = _pose_at(data, min(tt - t0, len(data["frames"]) / data["fps"] - 1 / data["fps"]))
                    else:
                        pose = data
                    break
        d = speed * max(0.0, t_walk - tt)
        arm.rotation_quaternion = qh
        arm.location = -fwd * d + qh @ Vector((o.x, o.y, 0))
        arm.keyframe_insert("rotation_quaternion", frame=f)
        arm.keyframe_insert("location", frame=f)
        local, loc = pose[0], pose[1]
        for pb in arm.pose.bones:
            k = _short(pb.name)
            pb.rotation_quaternion = local.get(k, Quaternion())
            pb.keyframe_insert("rotation_quaternion", frame=f)
            if k == "Hips":
                pb.location = loc
                pb.keyframe_insert("location", frame=f)
    return dict(segments=segs, frames=frames)
