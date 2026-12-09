"""Реалистичное окружение из материалов Poly Haven (CC0): земля по фото с воздуха/с земли (цвет, рельеф,
шероховатость), настоящие деревья, кусты, клочки травы, камни, скамейки, небо-HDRI (солнце и тени из него).
Скачать: tools/get_polyhaven.py -> datasets/blender/polyhaven/.
"""
import math
from pathlib import Path

import bpy

PH = Path(__file__).resolve().parent.parent / "datasets/blender/polyhaven"
SIZE_M = {"leafy_grass": 2.0, "sparse_grass": 2.0, "grass_ground": 2.5, "withered_grass": 2.0, "aerial_grass_rock": 15,
          "park_dirt": 3.0, "grass_path_2": 1.0, "aerial_asphalt_01": 30, "gravel_road": 2.0, "aerial_beach_01": 30,
          "snow_field_aerial": 80, "dirt_aerial_02": 20}
# земля: основная текстура, вторая (пятна), доля второй; предметы: (модель, сколько); клочки травы
ENVS = {
    "grass":   dict(a="aerial_grass_rock", b="grass_ground", c="sparse_grass",
                    props=[("island_tree_02", 4), ("tree_small_02", 4), ("shrub_02", 6), ("shrub_04", 5), ("boulder_01", 3)],
                    clumps=260, hdri=["kloofendal_48d_partly_cloudy_puresky", "kloofendal_43d_clear_puresky",
                                      "farm_field_puresky", "kloofendal_overcast_puresky"]),
    "park":    dict(a="aerial_grass_rock", b="leafy_grass", c="grass_ground", path="park_dirt",
                    props=[("island_tree_02", 6), ("tree_small_02", 5), ("shrub_02", 6), ("painted_wooden_bench", 4)],
                    clumps=150, hdri=["kloofendal_48d_partly_cloudy_puresky", "kloppenheim_06_puresky",
                                      "autumn_field_puresky"]),
    "asphalt": dict(a="aerial_asphalt_01", b="gravel_road", c=None, lines=True,
                    props=[("shrub_04", 4), ("tree_small_02", 2)], clumps=0,
                    hdri=["kloofendal_43d_clear_puresky", "kloofendal_overcast_puresky", "kloppenheim_06_puresky"]),
    "snow":    dict(a="snow_field_aerial", b=None, c=None,
                    props=[("dead_tree_trunk", 4), ("boulder_01", 3)], clumps=0,
                    hdri=["kloofendal_overcast_puresky", "kloofendal_43d_clear_puresky", "kloppenheim_06_puresky"]),
    "dirt":    dict(a="dirt_aerial_02", b="aerial_grass_rock", c=None,
                    props=[("dead_tree_trunk", 3), ("boulder_01", 5), ("shrub_04", 6), ("tree_small_02", 2)], clumps=60,
                    hdri=["autumn_field_puresky", "kloofendal_43d_clear_puresky", "farm_field_puresky"]),
    "beach":   dict(a="aerial_beach_01", b=None, c=None, props=[("boulder_01", 4)], clumps=0,
                    hdri=["kloofendal_43d_clear_puresky", "kloofendal_48d_partly_cloudy_puresky"]),
}


def available():
    return (PH / "textures").is_dir() and (PH / "models").is_dir() and (PH / "hdris").is_dir()


# ---------------- материал земли ----------------
def _img(nt, path, color):
    n = nt.nodes.new("ShaderNodeTexImage")
    n.image = bpy.data.images.load(str(path), check_existing=True)
    if not color:
        n.image.colorspace_settings.name = "Non-Color"
    return n


def _wpos(nt):
    g = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeNewGeometry"), None) or nt.nodes.new("ShaderNodeNewGeometry")
    return g.outputs["Position"]


def _tex_set(nt, tc, tex, scale_mul=1.0, rot=0.0, offset=(0, 0)):
    """Три карты одной текстуры по реальному размеру: (цвет, нормаль-цвет, шероховатость) сокеты."""
    m = nt.nodes.new("ShaderNodeMapping")
    s = 1.0 / (SIZE_M[tex] * scale_mul)
    m.inputs["Scale"].default_value = (s, s, s)
    m.inputs["Rotation"].default_value = (0, 0, rot)
    m.inputs["Location"].default_value = (offset[0], offset[1], 0)
    nt.links.new(_wpos(nt), m.inputs["Vector"])        # мировые координаты: размер текстуры не зависит от масштаба объекта
    d = PH / "textures" / tex
    col = _img(nt, d / "diffuse.jpg", True); nor = _img(nt, d / "nor_gl.jpg", False); rgh = _img(nt, d / "rough.jpg", False)
    for n in (col, nor, rgh):
        nt.links.new(m.outputs["Vector"], n.inputs["Vector"])
    return col.outputs["Color"], nor.outputs["Color"], rgh.outputs["Color"]


def _mix(nt, fac, a, b, kind="RGBA"):
    n = nt.nodes.new("ShaderNodeMix"); n.data_type = kind
    nt.links.new(fac, n.inputs["Factor"])
    ia = next(s for s in n.inputs if s.identifier == ("A_Color" if kind == "RGBA" else "A_Vector"))
    ib = next(s for s in n.inputs if s.identifier == ("B_Color" if kind == "RGBA" else "B_Vector"))
    nt.links.new(a, ia); nt.links.new(b, ib)
    return next(s for s in n.outputs if s.identifier == ("Result_Color" if kind == "RGBA" else "Result_Vector"))


def _mask(nt, tc, scale, lo, hi, seed):
    n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = scale; n.inputs["Detail"].default_value = 4
    mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Location"].default_value = (seed, seed * 0.7, 0)
    nt.links.new(_wpos(nt), mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], n.inputs["Vector"])
    r = nt.nodes.new("ShaderNodeMapRange")
    r.inputs["From Min"].default_value = lo; r.inputs["From Max"].default_value = hi
    nt.links.new(n.outputs["Fac"], r.inputs["Value"])
    return r.outputs["Result"]


def ground_material(spec, rng):
    m = bpy.data.materials.new("ground")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    col, nor, rgh = _tex_set(nt, tc, spec["a"], 1.0, rng.uniform(0, 6.28), (rng.random(), rng.random()))
    for key, sc, lo, hi in (("b", 0.06, 0.45, 0.6), ("c", 0.11, 0.55, 0.65)):
        if spec.get(key):
            c2, n2, r2 = _tex_set(nt, tc, spec[key], rng.uniform(1.0, 1.4), rng.uniform(0, 6.28), (rng.random(), rng.random()))
            f = _mask(nt, tc, sc, lo, hi, rng.uniform(0, 100))
            col = _mix(nt, f, col, c2); nor = _mix(nt, f, nor, n2); rgh = _mix(nt, f, rgh, r2)
    # крупные пятна яркости/цвета (на 10–30 м), чтобы не было видно повтора плиток
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    f = _mask(nt, tc, 0.025, 0.2, 0.8, rng.uniform(0, 100))
    vr = nt.nodes.new("ShaderNodeMapRange"); vr.inputs["To Min"].default_value = 0.9; vr.inputs["To Max"].default_value = 1.08
    nt.links.new(f, vr.inputs["Value"]); nt.links.new(vr.outputs["Result"], hsv.inputs["Value"])
    nt.links.new(col, hsv.inputs["Color"])
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])
    nm = nt.nodes.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = 1.0
    nt.links.new(nor, nm.inputs["Color"]); nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    sep = nt.nodes.new("ShaderNodeSeparateColor"); nt.links.new(rgh, sep.inputs["Color"])
    nt.links.new(sep.outputs[0], bsdf.inputs["Roughness"])
    bsdf.inputs["Specular IOR Level"].default_value = 0.3
    return m


def _flat(name, size, loc, mat, rot=0.0):
    bpy.ops.mesh.primitive_plane_add(size=1, location=loc)
    o = bpy.context.object; o.name = name; o.scale = (size[0], size[1], 1); o.rotation_euler.z = rot
    o.data.materials.append(mat)
    return o


# ---------------- предметы ----------------
_LIB = {}


def _model(name):
    """Импорт модели один раз в скрытую коллекцию; каждый вариант в файле (несколько кустов/клочков рядом) —
    своя коллекция с началом в (0,0,0). Дальше — экземпляры коллекций (дёшево). -> список вариантов."""
    if name in _LIB:
        return _LIB[name]
    lib = bpy.data.collections.get("_lib") or bpy.data.collections.new("_lib")
    if lib.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(lib)
    before = set(bpy.data.objects)
    f = next((PH / "models" / name).glob("*.gltf"))
    bpy.ops.import_scene.gltf(filepath=str(f))
    new = set(bpy.data.objects) - before
    roots = [o for o in new if o.parent is None or o.parent not in new]
    # один корень-пустышка с детьми-вариантами -> варианты = его дети
    if len(roots) == 1 and roots[0].type == "EMPTY" and len(roots[0].children) > 1:
        top = roots[0]
        roots = list(top.children)
        for r in roots:
            mw = r.matrix_world.copy(); r.parent = None; r.matrix_world = mw
    variants = []
    for i, r in enumerate(roots):
        col = bpy.data.collections.new(f"{name}_{i}"); lib.children.link(col)
        fam = [r] + list(r.children_recursive)
        for o in fam:
            for c in list(o.users_collection):
                c.objects.unlink(o)
            col.objects.link(o)
        r.location.x = 0; r.location.y = 0
        variants.append(col)
    for o in new:                                     # пустышка-корень, если осталась
        if not o.users_collection:
            bpy.data.objects.remove(o)
    bpy.context.view_layer.layer_collection.children["_lib"].exclude = True
    _LIB[name] = variants
    return variants


def _instance(col, loc, rot, scale):
    e = bpy.data.objects.new(col.name + "_i", None)
    e.instance_type = "COLLECTION"; e.instance_collection = col
    e.location = loc; e.rotation_euler.z = rot; e.scale = (scale,) * 3
    bpy.context.scene.collection.objects.link(e)
    return e


def _seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    k = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy + 1e-9)))
    return math.hypot(px - ax - k * dx, py - ay - k * dy)


def build(env, rng, cam_xy, cam_h):
    """Земля, предметы, небо. Человек — в (0, 0). Возвращает описание для разметки."""
    _LIB.clear()
    spec = ENVS[env]
    bpy.ops.mesh.primitive_plane_add(size=400)
    g = bpy.context.object; g.name = "ground"
    g.data.materials.append(ground_material(spec, rng))
    if spec.get("path"):                                       # дорожка в парке
        pm = bpy.data.materials.new("path"); pm.use_nodes = True
        nt = pm.node_tree; b = nt.nodes["Principled BSDF"]; tc = nt.nodes.new("ShaderNodeTexCoord")
        c, n, r = _tex_set(nt, tc, spec["path"])
        nt.links.new(c, b.inputs["Base Color"])
        nm = nt.nodes.new("ShaderNodeNormalMap"); nt.links.new(n, nm.inputs["Color"]); nt.links.new(nm.outputs[0], b.inputs["Normal"])
        _flat("path", (rng.uniform(2.0, 3.0), 400), (rng.choice([-1, 1]) * rng.uniform(3.5, 7), 0, 0.005), pm,
              rng.uniform(-0.5, 0.5))
    if spec.get("lines"):                                      # разметка парковки
        lm = bpy.data.materials.new("line"); lm.use_nodes = True
        lb = lm.node_tree.nodes["Principled BSDF"]; lb.inputs["Base Color"].default_value = (0.75, 0.75, 0.7, 1)
        lb.inputs["Roughness"].default_value = 0.7
        y0 = rng.choice([-1, 1]) * rng.uniform(4, 7); rot = rng.uniform(0, 3.14)
        for k in range(-7, 8):
            x = k * 2.6
            _flat("line", (0.12, 5.0), (x * math.cos(rot) - y0 * math.sin(rot), x * math.sin(rot) + y0 * math.cos(rot), 0.006),
                  lm, rot)

    def far(clear_actor=5.0, clear_cam=8.0, clear_line=4.0, r=30):
        for _ in range(200):
            x, y = rng.uniform(-r, r), rng.uniform(-r, r)
            if (math.hypot(x, y) > clear_actor and math.hypot(x - cam_xy[0], y - cam_xy[1]) > clear_cam
                    and _seg_dist(x, y, 0, 0, *cam_xy) > clear_line):
                return x, y
        return r, r
    placed = []
    for name, n in spec["props"]:
        cols = _model(name)
        tall = name.endswith("tree_01") or name.endswith("tree_02") or "island" in name
        for _ in range(rng.randint(max(1, n - 2), n)):
            x, y = far(clear_cam=10 if tall else 6)
            sc = rng.uniform(0.8, 1.2)
            if tall and cam_h < 12:
                sc *= 0.75
            _instance(rng.choice(cols), (x, y, 0), rng.uniform(0, 6.28), sc)
            placed.append(name)
    if spec["clumps"]:
        cols = _model("grass_medium_01")
        for _ in range(spec["clumps"]):
            x, y = far(clear_actor=2.5, clear_cam=3, clear_line=0, r=22)
            _instance(rng.choice(cols), (x, y, 0), rng.uniform(0, 6.28), rng.uniform(0.6, 1.3))
    sky = sky_hdri(rng.choice(spec["hdri"]), rng)
    return dict(props=len(placed), clumps=spec["clumps"], hdri=sky)


def sky_hdri(name, rng):
    w = bpy.data.worlds.new("world"); bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes["Background"]
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(PH / "hdris" / f"{name}.hdr"), check_existing=True)
    tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0, 0, rng.uniform(0, 6.28))
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0
    for attr, val in (("use_sun_shadow", True), ("sun_threshold", 5.0), ("sun_angle", math.radians(1.0))):
        if hasattr(w, attr):
            setattr(w, attr, val)
    return name
