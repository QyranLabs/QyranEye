"""Синтетический ролик «как с дрона» в Blender: окружение, камера дрона, человек со скелетом, действие.

    /Applications/Blender.app/Contents/MacOS/Blender -b -P tools/blender_scene.py -- \
        --env grass --action fall_side --height 10 --pitch 60 --seed 1 --out datasets/blender/clip.mp4

Только для проверки (стенд), НЕ для цифр точности: движения заданы ключевыми кадрами, человек — 3D-модель.
Рядом с видео пишется <имя>.json: действие, start_s/end_s, высота, угол, окружение (как строка labels.csv).
"""
import argparse
import json
import math
import random
import shutil
import subprocess
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_human  # noqa: E402  (человек и движения — отдельный файл)

FPS = 30
ENVS = ("grass", "park", "asphalt", "snow", "dirt", "beach")


# ---------------- окружение ----------------
def clear():
    """Пустая сцена (не read_factory_settings: он выключает дополнение MPFB)."""
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.armatures, bpy.data.cameras, bpy.data.lights,
                 bpy.data.worlds, bpy.data.actions):
        for d in list(coll):
            coll.remove(d)


def mat(name, build):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    build(nt, bsdf)
    return m


def noise_mix(nt, bsdf, c1, c2, scale, rough=0.9, c3=None, bump=0.3):
    """Цвет земли: две шкалы шума смешивают 2–3 цвета, плюс рельеф."""
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n1 = nt.nodes.new("ShaderNodeTexNoise"); n1.inputs["Scale"].default_value = scale
    n1.inputs["Detail"].default_value = 8
    n2 = nt.nodes.new("ShaderNodeTexNoise"); n2.inputs["Scale"].default_value = scale * 25
    n2.inputs["Detail"].default_value = 4
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"]); nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*c1, 1); ramp.color_ramp.elements[1].color = (*c2, 1)
    if c3:
        e = ramp.color_ramp.elements.new(0.5); e.color = (*c3, 1)
    mix = nt.nodes.new("ShaderNodeMath"); mix.operation = "ADD"
    nt.links.new(n1.outputs["Fac"], mix.inputs[0]); nt.links.new(n2.outputs["Fac"], mix.inputs[1])
    half = nt.nodes.new("ShaderNodeMath"); half.operation = "MULTIPLY"; half.inputs[1].default_value = 0.5
    nt.links.new(mix.outputs[0], half.inputs[0]); nt.links.new(half.outputs[0], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    b = nt.nodes.new("ShaderNodeBump"); b.inputs["Strength"].default_value = bump
    nt.links.new(n2.outputs["Fac"], b.inputs["Height"]); nt.links.new(b.outputs["Normal"], bsdf.inputs["Normal"])


GROUND = {
    "grass":   dict(c1=(0.03, 0.07, 0.015), c2=(0.10, 0.16, 0.04), c3=(0.07, 0.12, 0.03), scale=0.15),
    "park":    dict(c1=(0.035, 0.08, 0.02), c2=(0.12, 0.17, 0.05), c3=(0.08, 0.11, 0.035), scale=0.2),
    "asphalt": dict(c1=(0.03, 0.03, 0.03), c2=(0.10, 0.10, 0.095), scale=0.6, rough=0.8),
    "snow":    dict(c1=(0.42, 0.45, 0.52), c2=(0.68, 0.70, 0.76), scale=0.1, rough=0.6, bump=0.6),
    "dirt":    dict(c1=(0.10, 0.07, 0.04), c2=(0.24, 0.18, 0.11), c3=(0.16, 0.14, 0.07), scale=0.3),
    "beach":   dict(c1=(0.38, 0.31, 0.20), c2=(0.58, 0.50, 0.36), scale=0.25, rough=1.0),
}


def ground(env, rng):
    bpy.ops.mesh.primitive_plane_add(size=300)
    g = bpy.context.object; g.name = "ground"
    p = GROUND[env]
    g.data.materials.append(mat("ground", lambda nt, b: noise_mix(
        nt, b, p["c1"], p["c2"], p["scale"], p.get("rough", 0.9), p.get("c3"), p.get("bump", 0.3))))
    if env == "park":            # дорожка через кадр
        bpy.ops.mesh.primitive_plane_add(size=1, location=(rng.uniform(-6, -3), 0, 0.01))
        path = bpy.context.object; path.scale = (2.5, 300, 1)
        path.data.materials.append(mat("path", lambda nt, b: noise_mix(nt, b, (0.12, 0.11, 0.09), (0.21, 0.19, 0.16), 1.0)))
    if env == "asphalt":         # разметка парковки
        for k in range(-6, 7):
            bpy.ops.mesh.primitive_plane_add(size=1, location=(k * 2.7, -6, 0.01))
            ln = bpy.context.object; ln.scale = (0.12, 5, 1)
            ln.data.materials.append(mat("line", lambda nt, b: b.inputs["Base Color"].__setattr__(
                "default_value", (0.8, 0.8, 0.75, 1))))


def solid(name, color, rough=0.8):
    def build(nt, b):
        b.inputs["Base Color"].default_value = (*color, 1); b.inputs["Roughness"].default_value = rough
    return mat(name, build)


def _seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    k = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy + 1e-9)))
    return math.hypot(px - ax - k * dx, py - ay - k * dy)


def props(env, rng, cam_xy=(0.0, 0.0), cam_h=10.0, keep_clear=5.0):
    """Деревья, кусты, скамейки, камни, машины — подальше от человека (он в центре) и не между ним и дроном."""
    def far():
        while True:
            x, y = rng.uniform(-30, 30), rng.uniform(-30, 30)
            if (math.hypot(x, y) > keep_clear and math.hypot(x - cam_xy[0], y - cam_xy[1]) > 7
                    and _seg_dist(x, y, 0, 0, *cam_xy) > 4):
                return x, y
    trunk, leaves = solid("trunk", (0.12, 0.08, 0.05)), solid("leaves", (0.04, 0.12, 0.03))
    if env == "snow":
        leaves = solid("pine", (0.03, 0.08, 0.05))
    n_trees = {"grass": 8, "park": 12, "snow": 8, "dirt": 5, "asphalt": 3, "beach": 0}[env]
    for _ in range(n_trees):
        x, y = far(); h = rng.uniform(3, max(3.5, min(7, cam_h - 4)))
        bpy.ops.mesh.primitive_cylinder_add(radius=0.15, depth=h, location=(x, y, h / 2))
        bpy.context.object.data.materials.append(trunk)
        if env == "snow":
            bpy.ops.mesh.primitive_cone_add(radius1=1.4, depth=h * 0.8, location=(x, y, h * 0.6))
        else:
            bpy.ops.mesh.primitive_ico_sphere_add(radius=rng.uniform(1.2, 2.2), subdivisions=2, location=(x, y, h))
        bpy.context.object.data.materials.append(leaves)
        bpy.ops.object.shade_smooth()
    for _ in range({"park": 4, "asphalt": 0, "beach": 0}.get(env, 1)):     # скамейки
        x, y = far()
        bpy.ops.mesh.primitive_cube_add(location=(x, y, 0.45)); b = bpy.context.object
        b.scale = (0.9, 0.25, 0.05); b.rotation_euler.z = rng.uniform(0, 3.14)
        b.data.materials.append(solid("bench", (0.3, 0.18, 0.08)))
    for _ in range(rng.randint(3, 10)):                                       # камни / сугробы / мусор
        x, y = far()
        bpy.ops.mesh.primitive_ico_sphere_add(radius=rng.uniform(0.15, 0.5), subdivisions=2, location=(x, y, 0))
        bpy.context.object.scale.z = 0.5
        bpy.context.object.data.materials.append(solid("rock", (0.35, 0.33, 0.3) if env != "snow" else (0.9, 0.9, 0.95)))
    if env == "asphalt":                                                       # машины-коробки
        for k in range(rng.randint(2, 5)):
            x = rng.choice([-1, 1]) * rng.uniform(5, 15); y = -6 + rng.uniform(-1, 1)
            bpy.ops.mesh.primitive_cube_add(location=(x, y, 0.7)); c = bpy.context.object
            c.scale = (0.9, 2.2, 0.7)
            c.data.materials.append(solid("car", tuple(rng.uniform(0.05, 0.7) for _ in range(3)), 0.3))
            bpy.ops.object.modifier_add(type="BEVEL"); c.modifiers[-1].width = 0.2; c.modifiers[-1].segments = 3
    if env == "beach":                                                         # полотенца, зонт
        for _ in range(3):
            x, y = far()
            bpy.ops.mesh.primitive_plane_add(size=1, location=(x, y, 0.01)); t = bpy.context.object
            t.scale = (0.8, 1.8, 1); t.data.materials.append(solid("towel", tuple(rng.uniform(0.2, 0.9) for _ in range(3))))


def sky_and_sun(env, rng):
    w = bpy.data.worlds.new("world"); bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes["Background"]
    elev = rng.uniform(25, 65)
    az = rng.uniform(0, 360)
    try:
        sky = nt.nodes.new("ShaderNodeTexSky")
        for attr, val in (("sun_elevation", math.radians(elev)), ("sun_rotation", math.radians(az))):
            if hasattr(sky, attr):
                setattr(sky, attr, val)
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.12
    except Exception:
        bg.inputs["Color"].default_value = (0.5, 0.6, 0.8, 1)
    overcast = rng.random() < 0.35
    bpy.ops.object.light_add(type="SUN")
    sun = bpy.context.object
    sun.rotation_euler = (math.radians(90 - elev), 0, math.radians(az))
    sun.data.energy = 1.2 if overcast else rng.uniform(2.2, 3.2)
    sun.data.angle = math.radians(20 if overcast else 1.5)       # мягкие тени в пасмурно
    return dict(sun_elev=round(elev), overcast=overcast)


# ---------------- камера дрона ----------------
def drone_camera(height, pitch_deg, target, frames, rng, yaw_deg=None):
    """Камера на высоте height, смотрит вниз под pitch_deg (90 = строго вниз) на target; лёгкое покачивание."""
    cam_data = bpy.data.cameras.new("drone")
    cam_data.sensor_width = 6.17                                   # 1/2.3" как у маленьких дронов
    cam_data.angle = math.radians(79)                              # горизонтальный угол обзора ~79°
    cam = bpy.data.objects.new("drone", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    yaw = math.radians(rng.uniform(0, 360) if yaw_deg is None else yaw_deg)
    p = math.radians(pitch_deg)
    back = height / math.tan(p) if pitch_deg < 89.5 else 0.0
    base = Vector((target[0] - back * math.sin(yaw), target[1] - back * math.cos(yaw), height))
    rot0 = (math.radians(90 - pitch_deg), 0, -yaw)
    # дрон «висит»: медленный дрейф ~5–15 см и дрожание ~0.2° (сумма синусов)
    ph = [rng.uniform(0, 6.28) for _ in range(6)]
    for f in range(1, frames + 1):
        t = f / FPS
        cam.location = base + Vector((0.08 * math.sin(0.3 * t + ph[0]), 0.08 * math.sin(0.23 * t + ph[1]),
                                      0.05 * math.sin(0.17 * t + ph[2])))
        cam.rotation_euler = (rot0[0] + math.radians(0.25) * math.sin(1.1 * t + ph[3]),
                              math.radians(0.2) * math.sin(0.9 * t + ph[4]),
                              rot0[2] + math.radians(0.3) * math.sin(0.5 * t + ph[5]))
        cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_euler", frame=f)
    return cam


# ---------------- рендер ----------------
def setup_render(w, h, frames, samples):
    sc = bpy.context.scene
    engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    sc.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
    try:
        sc.eevee.taa_render_samples = samples
    except Exception:
        pass
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w, h, 100
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 1, frames
    sc.render.use_motion_blur = True
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 92
    sc.view_settings.view_transform = "Standard"          # AgX/Filmic слишком блёклые для «камеры дрона»
    sc.view_settings.exposure = -0.3


def encode(frames_dir, out):
    ff = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    subprocess.run([ff, "-v", "error", "-y", "-framerate", str(FPS), "-i", str(frames_dir / "f%04d.jpg"),
                    "-vf", "noise=alls=5:allf=t+u,unsharp=3:3:0.4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "medium", str(out)], check=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="grass", choices=ENVS)
    ap.add_argument("--action", default="fall_side", choices=sorted(blender_human.ACTIONS))
    ap.add_argument("--mocap", help="клипы Mixamo вместо --action: 'Имя|держать|переход|повторов;Имя2|...' (файлы рядом с --walk)")
    ap.add_argument("--walk", help="FBX Mixamo ходьбы (для подхода и прохожих)")
    ap.add_argument("--kind", default="fall", help="kind для разметки при --mocap: fall, fast_lie, slow_lie, sit, ...")
    ap.add_argument("--hold", type=float, default=10.0, help="сколько держать последний кадр (лежит), с")
    ap.add_argument("--height", type=float, default=10)
    ap.add_argument("--pitch", type=float, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--extras", type=int, default=-1, help="сколько прохожих (по умолчанию 0–2 случайно)")
    ap.add_argument("--frames", type=int, default=0, help="0 = по длине действия")
    ap.add_argument("--still", action="store_true", help="один кадр PNG (проверка)")
    ap.add_argument("--still_s", type=float, default=-1, help="секунда для --still (по умолчанию — конец)")
    ap.add_argument("--simple_env", action="store_true", help="старое простое окружение (без Poly Haven)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    out = Path(a.out).resolve(); out.parent.mkdir(parents=True, exist_ok=True)

    clear()
    cam_yaw = rng.uniform(0, 360)
    back = a.height / math.tan(math.radians(a.pitch)) if a.pitch < 89.5 else 0.0
    cam_xy = (-back * math.sin(math.radians(cam_yaw)), -back * math.cos(math.radians(cam_yaw)))
    import blender_env
    if blender_env.available() and not a.simple_env:      # реалистичное окружение (Poly Haven)
        light = blender_env.build(a.env, rng, cam_xy, a.height)
    else:
        ground(a.env, rng)
        props(a.env, rng, cam_xy, a.height)
        light = sky_and_sun(a.env, rng)
    actor = blender_human.make_person(rng, name="actor")
    if a.mocap:
        import blender_mocap as MC
        mdir = Path(a.walk).parent
        walk_clip = MC.load_clip(a.walk)
        rt_walk = MC.retarget(walk_clip, actor["arm"], in_place=True)
        chain, names = [], []
        for part in a.mocap.split(";"):                       # "Клип|держать_с|переход_с|повторов"
            f = part.split("|") + [None] * 3
            clip = MC.load_clip(mdir / f"{f[0]}.fbx")
            chain.append((MC.retarget(clip, actor["arm"]), float(f[1] or 0), float(f[2] or 0.4), int(f[3] or 1)))
            names.append(f[0])
        if a.hold and chain:                                   # последний клип держим a.hold с
            rt, h, xf, rep = chain[-1]; chain[-1] = (rt, max(h, a.hold), xf, rep)
        seq = MC.bake_chain(actor, rt_walk, chain, FPS, heading=rng.uniform(0, 2 * math.pi),
                            t_walk=rng.uniform(2.5, 3.5), stand_s=rng.uniform(0.0, 0.6))
        s0 = seq["segments"][0][0]
        on = MC.fall_onset(chain[0][0])
        start = round(s0 + on / chain[0][0]["fps"], 2) if (on is not None and a.kind in ("fall", "short_fall")) else s0
        end = seq["segments"][1][0] if a.kind == "short_fall" and len(seq["segments"]) > 1 else seq["frames"] / FPS
        act = dict(kind=a.kind, note="+".join(names), start_s=start, end_s=round(end, 2),
                   frames=seq["frames"], person=str(actor["info"]))
        a.action = "mocap"
    else:
        act = blender_human.animate(actor, a.action, rng, FPS, cam_yaw)
    n_extra = rng.randint(0, 2) if a.extras < 0 else a.extras
    for k in range(n_extra):
        ex = blender_human.make_person(rng, name=f"extra{k}")
        if a.mocap:
            MC.bake_walker(ex, MC.retarget(walk_clip, ex["arm"], in_place=True), FPS, act["frames"], rng)
        else:
            blender_human.animate_walker(ex, rng, FPS, act["frames"])
    frames = a.frames or act["frames"]
    drone_camera(a.height, a.pitch, (0, 0, 0), frames, rng, yaw_deg=cam_yaw)
    w, h = map(int, a.res.split("x"))
    setup_render(w, h, frames, a.samples)

    meta = dict(video=out.name, env=a.env, kind=act["kind"], action=a.action, note=act.get("note", ""),
                start_s=act["start_s"], end_s=act["end_s"], height_m=a.height, pitch=a.pitch,
                view="nadir" if a.pitch >= 80 else "oblique", seed=a.seed, extras=n_extra, frames=frames,
                fps=FPS, res=a.res, person=act["person"], **light)
    sc = bpy.context.scene
    if a.still:
        sc.frame_set(int((a.still_s if a.still_s >= 0 else frames / FPS - 0.1) * FPS))
        sc.render.image_settings.file_format = "PNG"
        sc.render.filepath = str(out)
        bpy.ops.render.render(write_still=True)
    else:
        tmp = out.parent / f".{out.stem}_frames"
        shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
        sc.render.filepath = str(tmp / "f")
        sc.render.use_file_extension = True
        bpy.ops.render.render(animation=True)
        encode(tmp, out)
        shutil.rmtree(tmp)
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print("SYN_DONE", json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
