#!/usr/bin/env python3
"""Make still ASCII / halftone art.

Sources (pick one):
  --preset neon_street | mountain_lake      our own scenes (adapt to any aspect)
  --scene my_scene.py                      a scene you wrote (references/writing-scenes.md)
  --image photo.jpg                        any picture
  --splat scan.ply | scan.splat            a 3D Gaussian splat, rendered from --cam
  --piece <slug>                           optional add-on: a piece from the ascii-magic-art library (needs node)

  render.py --preset neon_street --look ascii --aspect 9:16 --out art.png --preview prev.png
"""
import argparse
import importlib.util
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import aart  # noqa: E402

DETAIL = {"coarse": 0.75, "normal": 1.0, "fine": 1.33}


def load_scene(path):
    spec = importlib.util.spec_from_file_location("scene_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "scene"):
        sys.exit(f"{path} must define scene(cv)")
    return mod


def library_render(a):
    """Optional add-on: render an ascii-magic-art piece with its own renderer (node 18+)."""
    lib = os.path.join(ROOT, "library")
    cmd = [sys.executable, os.path.join(lib, "render_piece.py"), "--piece", a.piece, "--look", "dots" if a.look == "braille" else a.look,
           "--aspect", a.aspect, "--out", a.out]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        sys.exit(p.stderr.strip()[-1500:] or p.stdout)
    print(p.stdout.strip())


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--preset")
    src.add_argument("--scene")
    src.add_argument("--image")
    src.add_argument("--splat")
    src.add_argument("--piece")
    src.add_argument("--list-presets", action="store_true")
    ap.add_argument("--look", default="ascii", choices=aart.LOOKS)
    ap.add_argument("--aspect", default="9:16", choices=aart.SIZES)
    ap.add_argument("--detail", default="normal", choices=DETAIL)
    ap.add_argument("--bg", default="#09090b")
    ap.add_argument("--contrast", type=float, default=0.0, help="0..1, steeper tones")
    ap.add_argument("--knockout", default="auto", choices=("auto", "on", "off"),
                    help="turn a large flat white/black background into empty space (auto: images and splats only)")
    ap.add_argument("--cam", default="30,18,2.8,50", help="splat camera: yaw,pitch,distance(x scene radius),fov")
    ap.add_argument("--up", default="-y", help="splat up axis: -y (most 3DGS scans), y, z, -z")
    ap.add_argument("--out")
    ap.add_argument("--preview", help="also save a half-size copy to look at")
    a = ap.parse_args()

    presets = os.path.join(ROOT, "presets")
    if a.list_presets:
        for f in sorted(os.listdir(presets)):
            if f.endswith(".py"):
                doc = (load_scene(os.path.join(presets, f)).__doc__ or "").strip().splitlines()[0]
                print(f"{f[:-3]:<16} {doc}")
        return
    if not a.out:
        sys.exit("--out is required")
    if a.piece:
        library_render(a)
    else:
        gw, gh = aart.GRIDS[a.aspect]
        k = DETAIL[a.detail]
        gw, gh = round(gw * k), round(gh * k)
        opts = {}
        if a.preset or a.scene:
            path = os.path.join(presets, a.preset + ".py") if a.preset else a.scene
            if not os.path.exists(path):
                sys.exit(f"no preset/scene at {path}; try --list-presets")
            cv = aart.Canvas(gw, gh)
            opts = load_scene(path).scene(cv) or {}
            pic = cv.rgb
        elif a.image:
            pic = aart.load_image(a.image, a.aspect, k)
        else:
            import splat
            yaw, pitch, dist, fov = (float(v) for v in a.cam.split(","))
            g = splat.load(a.splat)
            pic = splat.render(g, gw * 2, gh * 2, yaw=yaw, pitch=pitch, dist=dist, fov=fov, up=a.up,
                               bg=tuple(aart.hex2rgb(a.bg)))
            opts = {"balance": 0.2}
        ko = a.knockout if (a.image or a.splat) else ("off" if a.knockout == "auto" else a.knockout)
        im = aart.render(pic, a.look, aart.SIZES[a.aspect], bg=a.bg, n_colors=opts.get("n", 52),
                         extras=opts.get("extras", ()), balance_k=opts.get("balance", 0.3), contrast=a.contrast,
                         knockout=ko)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        im.save(a.out, optimize=True)
        print(f"ok: {a.out} | {im.width}x{im.height} | look {a.look}")
    if a.preview:
        from PIL import Image
        im = Image.open(a.out)
        im.resize((im.width // 2, im.height // 2), Image.LANCZOS).save(a.preview)


if __name__ == "__main__":
    main()
