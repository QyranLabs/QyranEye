"""Скачать бесплатные (CC0) материалы Poly Haven для синтетических роликов: земля, деревья, кусты, трава, камни,
скамейка, небо (HDRI). -> datasets/blender/polyhaven/{textures,models,hdris}/<id>/...

    .venv/bin/python tools/get_polyhaven.py            # уже скачанное пропускает
"""
import json
import subprocess
import sys
from pathlib import Path

P = Path(__file__).resolve().parent.parent
OUT = P / "datasets/blender/polyhaven"
TEXTURES = ["leafy_grass", "sparse_grass", "grass_ground", "withered_grass", "aerial_grass_rock", "park_dirt",
            "grass_path_2", "aerial_asphalt_01", "gravel_road", "aerial_beach_01", "snow_field_aerial", "dirt_aerial_02"]
MODELS = ["island_tree_02", "tree_small_02", "fir_tree_01", "shrub_02", "shrub_04",
          "grass_medium_01", "boulder_01", "painted_wooden_bench", "dead_tree_trunk"]
HDRIS = ["kloofendal_48d_partly_cloudy_puresky", "kloofendal_43d_clear_puresky", "kloofendal_overcast_puresky",
         "kloppenheim_06_puresky", "autumn_field_puresky", "farm_field_puresky"]
UA = {"User-Agent": "qyraneye-blender-bench"}


def get(url, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return 0
    subprocess.run(["curl", "-sfL", "--http1.1", "--retry", "3", "-A", UA["User-Agent"], "-o", str(dst), url], check=True)
    return dst.stat().st_size          # curl: у python.org-Python в .venv нет корневых сертификатов


def files(asset):
    r = subprocess.run(["curl", "-sfL", "-A", UA["User-Agent"], f"https://api.polyhaven.com/files/{asset}"],
                       capture_output=True, check=True)
    return json.loads(r.stdout)


def main():
    total = 0
    for t in TEXTURES:
        f = files(t)
        for m in ("Diffuse", "nor_gl", "Rough"):
            if m in f:
                u = f[m]["2k"]["jpg"]["url"]
                total += get(u, OUT / "textures" / t / f"{m.lower()}.jpg")
        print("tex", t, f"{total / 1e6:.0f} MB", flush=True)
    for mdl in MODELS:
        g = files(mdl)["gltf"]["1k"]["gltf"]
        total += get(g["url"], OUT / "models" / mdl / Path(g["url"]).name)
        for rel, inc in g.get("include", {}).items():
            total += get(inc["url"], OUT / "models" / mdl / rel)
        print("model", mdl, f"{total / 1e6:.0f} MB", flush=True)
    for h in HDRIS:
        u = files(h)["hdri"]["2k"]["hdr"]["url"]
        total += get(u, OUT / "hdris" / f"{h}.hdr")
        print("hdri", h, f"{total / 1e6:.0f} MB", flush=True)
    print(f"готово, скачано {total / 1e6:.0f} MB")


if __name__ == "__main__":
    sys.exit(main())
