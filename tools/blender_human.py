"""Человек для синтетических роликов: MPFB (MakeHuman) + скелет Mixamo, одежда цветом по зонам тела,
движения ключевыми кадрами (функция позы от времени, запекается в каждый кадр).

Оси (пространство скелета в покое): человек смотрит в -Y, его левая сторона = +X, вверх = +Z.
Поворот кости задаётся в этих осях и пересчитывается в локальные оси кости.
"""
import math

import bpy
from mathutils import Quaternion, Vector

from bl_ext.blender_org.mpfb.services.humanservice import HumanService
from bl_ext.blender_org.mpfb.services.targetservice import TargetService

X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
B = "mixamorig:"


# ---------------- человек ----------------
def _attr_rest(obj):
    me = obj.data
    a = me.attributes.get("rest") or me.attributes.new("rest", "FLOAT_VECTOR", "POINT")
    co = [0.0] * (3 * len(me.vertices))
    if me.shape_keys:                       # MPFB задаёт рост/вес ключами формы: берём итоговую форму
        k = obj.shape_key_add(name="_mix", from_mix=True)
        k.data.foreach_get("co", co)
        obj.shape_key_remove(k)
    else:
        me.vertices.foreach_get("co", co)
    a.data.foreach_set("vector", co)


def _clothes_material(name, z, x, colors, sleeves_x, shorts):
    """Цвет по положению вершины в покое: волосы, кожа (голова, кисти, ноги в шортах), рубашка, штаны, обувь."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.85
    at = nt.nodes.new("ShaderNodeAttribute"); at.attribute_name = "rest"
    sep = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(at.outputs["Vector"], sep.inputs[0])
    absx = nt.nodes.new("ShaderNodeMath"); absx.operation = "ABSOLUTE"; nt.links.new(sep.outputs["X"], absx.inputs[0])

    def cmp(sock, op, v):
        n = nt.nodes.new("ShaderNodeMath"); n.operation = op; n.inputs[1].default_value = v
        nt.links.new(sock, n.inputs[0]); return n.outputs[0]

    def mul(a, b):
        n = nt.nodes.new("ShaderNodeMath"); n.operation = "MULTIPLY"; nt.links.new(a, n.inputs[0]); nt.links.new(b, n.inputs[1])
        return n.outputs[0]

    def orr(a, b):
        n = nt.nodes.new("ShaderNodeMath"); n.operation = "MAXIMUM"; nt.links.new(a, n.inputs[0]); nt.links.new(b, n.inputs[1])
        return n.outputs[0]

    def mix(col_sock, fac, rgb):
        n = nt.nodes.new("ShaderNodeMix"); n.data_type = "RGBA"
        nt.links.new(fac, n.inputs["Factor"])
        a_in = next(s for s in n.inputs if s.identifier == "A_Color")
        b_in = next(s for s in n.inputs if s.identifier == "B_Color")
        if col_sock is None:
            a_in.default_value = (*colors["shirt"], 1)
        else:
            nt.links.new(col_sock, a_in)
        b_in.default_value = (*rgb, 1)
        return next(s for s in n.outputs if s.identifier == "Result_Color")

    zs, xs = sep.outputs["Z"], absx.outputs[0]
    pants = cmp(zs, "LESS_THAN", z["waist"])
    shoes = cmp(zs, "LESS_THAN", z["ankle"] + 0.03)
    skin = orr(cmp(zs, "GREATER_THAN", z["neck"]), cmp(xs, "GREATER_THAN", sleeves_x))
    if shorts:
        skin = orr(skin, mul(cmp(zs, "LESS_THAN", z["knee"] + 0.05), cmp(zs, "GREATER_THAN", z["ankle"] + 0.03)))
    hair = mul(cmp(zs, "GREATER_THAN", z["hair"]), cmp(sep.outputs["Y"], "GREATER_THAN", z["hair_y"]))
    hair = orr(hair, cmp(zs, "GREATER_THAN", z["top"]))
    c = mix(None, pants, colors["pants"])
    c = mix(c, shoes, colors["shoes"])
    c = mix(c, skin, colors["skin"])
    c = mix(c, hair, colors["hair"])
    nt.links.new(c, bsdf.inputs["Base Color"])
    return m


SKINS = [(0.80, 0.60, 0.48), (0.65, 0.45, 0.33), (0.45, 0.30, 0.20), (0.28, 0.18, 0.12), (0.85, 0.68, 0.56)]
HAIRS = [(0.02, 0.015, 0.01), (0.10, 0.06, 0.03), (0.35, 0.25, 0.12), (0.5, 0.5, 0.5)]
CLOTH = [(0.6, 0.05, 0.05), (0.05, 0.1, 0.45), (0.9, 0.9, 0.88), (0.05, 0.05, 0.05), (0.15, 0.3, 0.12),
         (0.8, 0.55, 0.1), (0.35, 0.35, 0.4), (0.5, 0.1, 0.4), (0.1, 0.45, 0.6), (0.55, 0.45, 0.35)]


MPFB_DATA = None


def _mpfb_data():
    """Папка данных MPFB с наборами MakeHuman (кожа, волосы, одежда, CC0). None — наборов нет."""
    global MPFB_DATA
    if MPFB_DATA is None:
        from pathlib import Path
        d = Path(bpy.utils.resource_path("USER")) / "mpfb" / "data"
        MPFB_DATA = d if (d / "clothes").is_dir() and (d / "skins").is_dir() else False
    return MPFB_DATA or None


OUTFITS = {
    "male": dict(suits=["male_casualsuit01", "male_casualsuit02", "male_casualsuit03", "male_casualsuit04",
                        "male_casualsuit05", "male_casualsuit06", "male_worksuit01"],
                 tops=["namuhekam_male_polo_shirt", "elvs_crude_t-shirt_male", "toigo_basic_tucked_t-shirt",
                       "toigo_fisherman_sweater"],
                 bottoms=["cortu_cargo_pants", "toigo_wool_pants", "cortu_jeans_shorts"],
                 shoes=["shoes01", "shoes02", "shoes03", "shoes04", "shoes05", "shoes06", "toigo_ankle_boots_male"],
                 hair=["short01", "short02", "short03", "short04", "afro01"]),
    "female": dict(suits=["female_casualsuit01", "female_casualsuit02", "female_sportsuit01"],
                   tops=["joepal_crude_t-shirt_female", "toigo_basic_tucked_t-shirt", "toigo_fisherman_sweater",
                         "toigo_keyhole_tank_top"],
                   bottoms=["toigo_harem_pants", "toigo_wool_pants", "cortu_jeans_shorts", "cortu_cargo_pants"],
                   shoes=["toigo_flats", "toigo_ballet_flats", "toigo_ankle_boots_female", "shoes01", "shoes03"],
                   hair=["bob01", "bob02", "long01", "ponytail01", "braid01", "short02"]),
}


def _mhclo(data, kind, name):
    d = data / kind / name
    f = next(d.glob("*.mhclo"), None) if d.is_dir() else None
    return str(f) if f else None


def dress(bm, rng, data, male, race, age):
    """Кожа, брови, волосы, одежда из наборов MakeHuman (на сетку со скелетом)."""
    sex = "male" if male else "female"
    skin = data / "skins" / f"{age}_{race}_{sex}"
    mat = next(skin.glob("*.mhmat"), None)
    if mat:
        HumanService.set_character_skin(str(mat), bm, skin_type="MAKESKIN")
    o = OUTFITS[sex]
    items = [("Eyebrows", f"eyebrow{rng.randint(1, 12):03d}", "eyebrows"), ("Hair", rng.choice(o["hair"]), "hair")]
    if rng.random() < 0.4:
        items.append(("Clothes", rng.choice(o["suits"]), "clothes"))
    else:
        items += [("Clothes", rng.choice(o["tops"]), "clothes"), ("Clothes", rng.choice(o["bottoms"]), "clothes")]
    items.append(("Clothes", rng.choice(o["shoes"]), "clothes"))
    used = []
    for typ, name, folder in items:
        f = _mhclo(data, folder, name)
        if f:
            try:
                HumanService.add_mhclo_asset(f, bm, asset_type=typ, subdiv_levels=0, material_type="MAKESKIN")
                used.append(name)
            except Exception as e:                      # одна вещь не загрузилась — человек без неё, не падаем
                print("asset fail", name, e)
    return used


# Рост тела MPFB (м) при macro height 0.2/0.35/0.5/0.65/0.8 — замерено в Blender 5.3 (age 0.5, scale 0.1).
# Зависит от пола и расы, поэтому macro height подбираем по нужному росту в метрах.
_H_KNOTS = (0.2, 0.35, 0.5, 0.65, 0.8)
_H_TABLE = {
    (False, "asian"): (1.28, 1.39, 1.50, 1.70, 1.91), (False, "caucasian"): (1.40, 1.50, 1.61, 1.81, 2.02),
    (False, "african"): (1.46, 1.57, 1.67, 1.87, 2.08), (True, "asian"): (1.42, 1.53, 1.63, 1.83, 2.04),
    (True, "caucasian"): (1.54, 1.65, 1.75, 1.95, 2.16), (True, "african"): (1.60, 1.71, 1.81, 2.01, 2.23),
}


def _macro_height(male, race, metres):
    hs = _H_TABLE[(male, race)]
    for i in range(len(hs) - 1):
        if metres <= hs[i + 1] or i == len(hs) - 2:
            t = (metres - hs[i]) / (hs[i + 1] - hs[i])
            return min(1.0, max(0.0, _H_KNOTS[i] + t * (_H_KNOTS[i + 1] - _H_KNOTS[i])))


def make_person(rng, name="actor"):
    macro = TargetService.get_default_macro_info_dict()
    male = rng.random() < 0.5
    race = rng.choice(["caucasian", "caucasian", "asian", "asian", "african"])
    # реальный рост взрослых: мужчины ~1.75 ± 0.07 м, женщины ~1.63 ± 0.06 м
    metres = min(1.90, max(1.62, rng.gauss(1.75, 0.07))) if male else min(1.76, max(1.52, rng.gauss(1.63, 0.06)))
    macro["gender"] = 1.0 if male else 0.0
    macro["race"] = {"asian": 0.0, "caucasian": 0.0, "african": 0.0}; macro["race"][race] = 1.0
    macro["height"] = _macro_height(male, race, metres)
    macro["weight"] = rng.uniform(0.3, 0.75)
    macro["muscle"] = rng.uniform(0.3, 0.7)
    macro["age"] = rng.uniform(0.3, 0.7)
    data = _mpfb_data()
    age = "young" if macro["age"] < 0.55 else "middleage"
    bm = HumanService.create_human(scale=0.1, macro_detail_dict=macro)
    bpy.context.view_layer.update()
    miss = metres - bm.dimensions.z                      # вес/возраст тоже меняют рост — одна поправка
    if abs(miss) > 0.02:
        bpy.data.objects.remove(bm)
        macro["height"] = _macro_height(male, race, metres + miss)
        bm = HumanService.create_human(scale=0.1, macro_detail_dict=macro)
    bm.name = name
    _attr_rest(bm)
    HumanService.add_builtin_rig(bm, "mixamo")
    arm = bm.parent
    arm.name = name + ".rig"
    if data:                                             # реалистичный вид из наборов MakeHuman
        used = dress(bm, rng, data, male, race, age)
        arm.rotation_mode = "QUATERNION"
        for pb in arm.pose.bones:
            pb.rotation_mode = "QUATERNION"
        bones = arm.data.bones
        hz = lambda b: bones[B + b].head_local.z
        info = dict(height=round(bm.dimensions.z, 2), hip=hz("LeftUpLeg"), thigh=hz("LeftUpLeg") - hz("LeftLeg"),
                    shin=hz("LeftLeg") - hz("LeftFoot"), sex="m" if male else "f", race=race, outfit=used)
        arm["info"] = str(info)
        return dict(arm=arm, mesh=bm, info=info)
    bones = arm.data.bones
    hz = lambda b: bones[B + b].head_local.z
    z = dict(waist=hz("Spine") + 0.02, neck=hz("Neck") - 0.02, knee=hz("LeftLeg"), ankle=hz("LeftFoot"),
             top=hz("Head") + 0.17, hair=hz("Head") + 0.05, hair_y=0.0)
    shoulder_x, elbow_x, wrist_x = (abs(bones[B + n].head_local.x) for n in ("LeftArm", "LeftForeArm", "LeftHand"))
    long_sleeve = rng.random() < 0.5
    sleeves_x = wrist_x - 0.01 if long_sleeve else (shoulder_x + elbow_x) / 2
    shirt, pants = rng.sample(CLOTH, 2)
    colors = dict(shirt=shirt, pants=pants, shoes=rng.choice([(0.03, 0.03, 0.03), (0.8, 0.8, 0.8), (0.3, 0.2, 0.1)]),
                  skin=rng.choice(SKINS), hair=rng.choice(HAIRS))
    bm.data.materials.clear()
    bm.data.materials.append(_clothes_material(name + "_mat", z, None, colors, sleeves_x,
                                               shorts=rng.random() < 0.25))
    for p in bm.data.polygons:
        p.material_index = 0
    arm.rotation_mode = "QUATERNION"
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    info = dict(height=round(bm.dimensions.z, 2), hip=hz("LeftUpLeg"), thigh=hz("LeftUpLeg") - hz("LeftLeg"),
                shin=hz("LeftLeg") - hz("LeftFoot"), long_sleeve=long_sleeve,
                shirt=[round(c, 2) for c in shirt], pants=[round(c, 2) for c in pants])
    arm["info"] = str(info)
    return dict(arm=arm, mesh=bm, info=info)


# ---------------- поза ----------------
def _bone_q(arm, bone, rots):
    """rots: [(ось в осях скелета, градусы), ...] -> кватернион в локальных осях кости."""
    q = Quaternion()
    for axis, deg in rots:
        q = Quaternion(axis, math.radians(deg)) @ q
    r = arm.data.bones[B + bone].matrix_local.to_quaternion()
    return r.inverted() @ q @ r


def _ease(x):
    x = min(1.0, max(0.0, x)); return x * x * (3 - 2 * x)


def _grav(x):
    x = min(1.0, max(0.0, x)); return x * x


def lerp(a, b, k):
    return a + (b - a) * k


def stand_pose():
    return {"LeftArm": [(Y, 50)], "RightArm": [(Y, -50)], "LeftForeArm": [(X, -10)], "RightForeArm": [(X, -10)]}


def merge(*poses):
    out = {}
    for p in poses:
        for k, v in p.items():
            out.setdefault(k, []).extend(v)
    return out


def walk_pose(t, amp=1.0):
    w = 2 * math.pi * 0.9 * t
    s = math.sin(w)
    return {"LeftUpLeg": [(X, -25 * s * amp)], "RightUpLeg": [(X, 25 * s * amp)],
            "LeftLeg": [(X, 35 * max(0, math.sin(w - 1.2)) * amp)], "RightLeg": [(X, 35 * max(0, -math.sin(w - 1.2)) * amp)],
            "LeftArm": [(Y, 50), (X, 18 * s * amp)], "RightArm": [(Y, -50), (X, -18 * s * amp)],
            "LeftForeArm": [(X, -15)], "RightForeArm": [(X, -15)]}


def crouch_pose(k, info, kneel=False):
    """k 0..1: присед (ступни на месте) или на колени. Возвращает (кости, опускание таза)."""
    if kneel:
        a = 90 * k
        drop = info["shin"] * math.sin(math.radians(a))
        return {"LeftLeg": [(X, a)], "RightLeg": [(X, a)], "LeftFoot": [(X, -a * 0.5)], "RightFoot": [(X, -a * 0.5)],
                "Spine": [(X, 10 * k)]}, drop
    a = 70 * k
    drop = (info["thigh"] + info["shin"]) * (1 - math.cos(math.radians(a)))
    return {"LeftUpLeg": [(X, -a)], "RightUpLeg": [(X, -a)], "LeftLeg": [(X, 2 * a)], "RightLeg": [(X, 2 * a)],
            "LeftFoot": [(X, -a)], "RightFoot": [(X, -a)], "Spine": [(X, 0.5 * a)], "Spine1": [(X, 0.3 * a)]}, drop


def sit_pose(k, info, lie_back=0.0):
    """Сел на землю, ноги вперёд (k 0..1); откинуться на спину (lie_back 0..1) — наклон всего тела вокруг таза
    (tilt в sit_tilt), бёдра при этом выпрямляются, чтобы ноги остались на земле."""
    a = 90 * k * (1 - lie_back)
    drop = (info["hip"] - 0.1) * k
    up = 1 - lie_back
    return {"LeftUpLeg": [(X, -a)], "RightUpLeg": [(X, -a)], "LeftLeg": [(X, 25 * k * up)],
            "RightLeg": [(X, 25 * k * up)], "Spine": [(X, 15 * k * up)],
            "LeftArm": [(Y, 50 - 20 * k * up), (X, 30 * k * up)],
            "RightArm": [(Y, -50 + 20 * k * up), (X, 30 * k * up)]}, drop


def sit_tilt(lie_back):
    return [(X, -90 * lie_back)]


def limp_arms(k):
    return {"LeftArm": [(Y, 50 - 60 * k)], "RightArm": [(Y, -50 + 60 * k)],
            "LeftForeArm": [(X, -10 - 30 * k)], "RightForeArm": [(X, -10 - 30 * k)]}


# ---------------- запекание ----------------
def bake(person, pose_fn, frames, fps):
    """pose_fn(t) -> dict(loc=(x,y,z), heading=рад, tilt=[(ось в осях тела, градусы)], bones={...})."""
    arm = person["arm"]
    for f in range(1, frames + 1):
        p = pose_fn((f - 1) / fps)
        q = Quaternion(Z, p["heading"] + math.pi / 2)
        qt = Quaternion()
        for axis, deg in p.get("tilt", []):
            qt = Quaternion(axis, math.radians(deg)) @ qt
        arm.rotation_quaternion = q @ qt
        pv = Vector(p.get("pivot", (0, 0, 0)))          # наклон вокруг точки тела (например, таза), а не ступней
        arm.location = Vector(p["loc"]) + q @ pv - (q @ qt) @ pv
        arm.keyframe_insert("rotation_quaternion", frame=f)
        arm.keyframe_insert("location", frame=f)
        bones = p.get("bones", {})
        for pb in arm.pose.bones:
            name = pb.name[len(B):]
            pb.rotation_quaternion = _bone_q(arm, name, bones[name]) if name in bones else Quaternion()
            pb.keyframe_insert("rotation_quaternion", frame=f)


def _walk_in(t, heading, t_walk, speed=1.3):
    """Идёт к точке (0,0) t_walk секунд и останавливается."""
    d = speed * max(0.0, t_walk - t)
    return (-math.cos(heading) * d, -math.sin(heading) * d)


# ---------------- действия ----------------
ACTIONS = {"walk", "fall_side", "fall_along", "fall_knees", "faint", "short_fall", "fast_lie", "slow_lie", "sit",
           "squat", "pushups"}
KIND = {"fall_side": ("fall", "side"), "fall_along": ("fall", "along"), "fall_knees": ("fall", "knees"),
        "faint": ("fall", "faint"), "short_fall": ("short_fall", ""), "fast_lie": ("fast_lie", ""),
        "slow_lie": ("slow_lie", ""), "sit": ("sit", ""), "squat": ("squat", ""), "pushups": ("pushups", ""),
        "walk": ("walk", "")}


def animate(person, action, rng, fps, cam_yaw_deg):
    info = person["info"]
    va = math.atan2(math.cos(math.radians(cam_yaw_deg)), math.sin(math.radians(cam_yaw_deg)))   # куда смотрит камера
    along = action == "fall_along"
    heading = va + (rng.choice([-1, 1]) * math.pi / 2 if along else rng.choice([0, math.pi]))
    if action not in ("fall_side", "fall_along"):
        heading = rng.uniform(0, 2 * math.pi)
    side = rng.choice([-1, 1])                    # в какую сторону падает (+ = влево)
    tw = rng.uniform(2.5, 3.5)                    # идёт до точки
    t0 = tw + rng.uniform(0.3, 1.0)               # начало действия
    lie_r = 0.17                                  # полтела: лежит на боку
    kind, note = KIND[action]

    def base(t, bones, tilt=(), z=0.0, pivot=(0, 0, 0)):
        x, y = _walk_in(t, heading, tw)
        if t < tw:
            bones = walk_pose(t)
        return dict(loc=(x, y, z), heading=heading, tilt=list(tilt), bones=bones, pivot=pivot)

    if action == "walk":
        T = 12.0
        def fn(t):
            x, y = 1.3 * (t - T / 2) * math.cos(heading), 1.3 * (t - T / 2) * math.sin(heading)
            return dict(loc=(x, y, 0), heading=heading, tilt=[], bones=walk_pose(t))
        end, start = T, 0.0
    elif action in ("fall_side", "fall_along", "short_fall"):
        Tf = rng.uniform(0.55, 0.8)
        lie = 2.5 if action == "short_fall" else rng.uniform(10, 12)
        T = t0 + Tf + lie + (3.5 if action == "short_fall" else 0.5)
        def fn(t):
            k = _grav((t - t0) / Tf)
            if action == "short_fall" and t > t0 + Tf + lie:          # встаёт за 1.5 с
                k = 1 - _ease((t - t0 - Tf - lie) / 1.5)
            bounce = 4 * math.exp(-8 * max(0, t - t0 - Tf)) * math.sin(25 * max(0, t - t0 - Tf)) if t > t0 + Tf else 0
            bones = merge(stand_pose(), {"LeftUpLeg": [(X, -10 * k)], "RightUpLeg": [(X, -15 * k)],
                                         "LeftLeg": [(X, 20 * k)], "RightLeg": [(X, 25 * k)]},
                          {"LeftArm": [(Y, -40 * k * side)], "RightArm": [(Y, -40 * k * side)]})
            return base(t, bones if t >= tw else None, tilt=[(Y, side * (88 * k + bounce))], z=lie_r * k)
        start, end = t0, t0 + Tf + lie
    elif action in ("fall_knees", "faint"):
        Tk, Tt = (0.35, 0.6) if action == "fall_knees" else (rng.uniform(1.5, 2.2), rng.uniform(0.9, 1.3))
        lie = rng.uniform(10, 12) if action == "fall_knees" else rng.uniform(15, 17)
        T = t0 + Tk + Tt + lie + 0.5
        def fn(t):
            k1 = _ease((t - t0) / Tk) if action == "faint" else _grav((t - t0) / Tk)
            k2 = _grav((t - t0 - Tk) / Tt)
            cb, drop = crouch_pose(k1, info, kneel=True)
            bones = merge(cb, limp_arms(k1 if action == "faint" else 0.3 * k1) if t >= t0 else stand_pose())
            if t < t0:
                bones = stand_pose()
            return base(t, bones, tilt=[(Y, side * 85 * k2)], z=-drop * (1 - k2) + lie_r * k2 - 0.05 * k2)
        start, end = t0, t0 + Tk + Tt + lie
    elif action in ("fast_lie", "slow_lie"):
        Ts, Tb = (0.5, 0.5) if action == "fast_lie" else (rng.uniform(2, 2.5), rng.uniform(2, 2.5))
        lie = rng.uniform(8, 9) if action == "fast_lie" else rng.uniform(15, 16)
        T = t0 + Ts + Tb + lie + 0.5
        def fn(t):
            k1 = _ease((t - t0) / Ts); k2 = _ease((t - t0 - Ts) / Tb)
            bones, drop = sit_pose(k1, info, k2)
            return base(t, bones if t >= t0 else stand_pose(), z=-drop + 0.05 * k2, tilt=sit_tilt(k2),
                        pivot=(0, 0, info["hip"]))
        start, end = t0, t0 + Ts + Tb + lie
    elif action == "sit":
        Ts, hold = rng.uniform(1.2, 2.0), 10.0
        T = t0 + Ts + hold + 0.5
        def fn(t):
            bones, drop = sit_pose(_ease((t - t0) / Ts), info)
            return base(t, bones if t >= t0 else stand_pose(), z=-drop)
        start, end = t0, t0 + Ts + hold
    elif action == "squat":
        Ts, hold = rng.uniform(0.8, 1.2), 10.0
        T = t0 + Ts + hold + 1.5
        def fn(t):
            k = _ease((t - t0) / Ts) - _ease((t - t0 - Ts - hold) / 1.0)
            bones, drop = crouch_pose(k, info)
            return base(t, merge(bones, stand_pose()) if t >= t0 else stand_pose(), z=-drop)
        start, end = t0, t0 + Ts + hold
    elif action == "pushups":
        Td, reps = 1.2, rng.randint(6, 10)
        T = t0 + Td + reps * 1.1 + Td + 1.0
        def fn(t):
            k = _ease((t - t0) / Td) - _ease((t - t0 - Td - reps * 1.1) / Td)
            ph = max(0.0, min(reps * 1.1, t - t0 - Td))
            dip = 0.5 - 0.5 * math.cos(2 * math.pi * ph / 1.1) if 0 < ph < reps * 1.1 else 0.0
            tilt = 70 * k + 9 * dip * k
            bones = merge({"LeftArm": [(Y, 60), (X, -85 * k)], "RightArm": [(Y, -60), (X, -85 * k)],
                           "LeftForeArm": [(X, -70 * dip * k)], "RightForeArm": [(X, -70 * dip * k)]})
            return base(t, bones if t >= t0 else stand_pose(), tilt=[(X, tilt)])
        start, end = t0, t0 + Td + reps * 1.1
    else:
        raise ValueError(action)

    frames = int(T * fps)
    bake(person, fn, frames, fps)
    return dict(kind=kind, note=note, start_s=round(start, 2), end_s=round(min(end, frames / fps), 2),
                frames=frames, person=str(info))


def animate_walker(person, rng, fps, frames):
    """Прохожий: идёт по прямой мимо, на 4–12 м от актёра."""
    h = rng.uniform(0, 2 * math.pi)
    off = rng.choice([-1, 1]) * rng.uniform(4, 12)
    sp = rng.uniform(1.0, 1.5)
    T = frames / fps
    ph = rng.uniform(0, 1)

    def fn(t):
        s = sp * (t - T / 2)
        x = s * math.cos(h) - off * math.sin(h)
        y = s * math.sin(h) + off * math.cos(h)
        return dict(loc=(x, y, 0), heading=h, tilt=[], bones=walk_pose(t + ph))
    bake(person, fn, frames, fps)
