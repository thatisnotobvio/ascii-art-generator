#!/usr/bin/env python3
"""Optional add-on: render a piece from the ascii-magic-art library (MIT) with its own renderer (needs node 18+).

  render.py --piece cyberpunk-alley --look ascii --aspect 9:16 --out art.png
  render.py --file my_scene.js     --look dots  --aspect 1:1  --out art.png
  render.py --image photo.jpg      --look dots  --aspect 4:5  --out art.png

Looks: original, ascii, dots, dense, numbers, binary, letters, blocks, squares, lines, dither.
"""
import argparse
import base64
import io
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ARCHIVE = os.path.join(HERE, "engine.tar.gz")


def engine_dir():
    """Unpack the bundled engine once into a cache folder (the skill keeps it as one archive)."""
    import hashlib
    import tarfile
    key = hashlib.sha1(open(ARCHIVE, "rb").read()).hexdigest()[:12]
    root = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "ascii-art-engine", key)
    if not os.path.exists(os.path.join(root, "package.json")):
        os.makedirs(root, exist_ok=True)
        with tarfile.open(ARCHIVE) as t:
            t.extractall(root, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(root)
    return root


ENGINE = engine_dir()
SIZES = {"9:16": (1080, 1920), "1:1": (1080, 1080), "4:5": (1080, 1350), "16:9": (1920, 1080)}
# picture grids for --image (and suggested grids for custom scene pieces)
IMAGE_GRID = {"9:16": (108, 192), "1:1": (144, 144), "4:5": (128, 160), "16:9": (192, 108)}
LOOKS = ("original", "ascii", "dots", "dense", "numbers", "binary", "letters", "blocks", "squares", "lines", "dither")


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit((p.stderr or p.stdout).strip()[-2000:])
    return p.stdout


def localize(path, tmp):
    """Copy a piece file next to the engine imports: '../lib/x.js' -> absolute engine path."""
    src = open(path, encoding="utf-8").read()
    src = re.sub(r"""(["'])\.\./lib/""", lambda m: m.group(1) + "file://" + ENGINE + "/lib/", src)
    out = os.path.join(tmp, "piece.mjs")
    open(out, "w", encoding="utf-8").write(src)
    return out


def image_piece(img_path, aspect, tmp, sharpen=0.6):
    import numpy as np
    from PIL import Image, ImageFilter
    w, h = IMAGE_GRID[aspect]
    im = Image.open(img_path).convert("RGB")
    sw, sh = im.size
    target = w / h
    if sw / sh > target:
        nw = int(sh * target)
        im = im.crop(((sw - nw) // 2, 0, (sw - nw) // 2 + nw, sh))
    else:
        nh = int(sw / target)
        im = im.crop((0, (sh - nh) // 2, sw, (sh - nh) // 2 + nh))
    im = im.resize((w * 4, h * 4), Image.LANCZOS).filter(ImageFilter.UnsharpMask(radius=3, percent=int(sharpen * 150), threshold=2))
    a = np.asarray(im.resize((w, h), Image.LANCZOS), np.uint8)
    b64 = base64.b64encode(a.tobytes()).decode()
    js = f"""import {{ Canvas, balance, fitPalette, paletteMeta, encoder, DOTS }} from "file://{ENGINE}/lib/scene.js";
const W = {w}, H = {h};
const raw = Buffer.from("{b64}", "base64");
const base = new Canvas(W, H);
for (let i = 0; i < W * H * 3; i++) base.rgb[i] = raw[i];
balance(base, 0.25);
const PAL = fitPalette(base, {{ n: 56 }});
export const meta = {{ slug: "image", name: "Image", category: "image", note: "", tags: [], cols: W, rows: H, fps: 1,
  cell: "square", look: "dots", dots: DOTS, palette: paletteMeta(PAL) }};
export default function create() {{ const enc = encoder(PAL); return () => enc(base); }}
"""
    out = os.path.join(tmp, "image_piece.mjs")
    open(out, "w").write(js)
    return out


def piece_meta(piece_file):
    out = run(["node", "-e", f"import('file://{piece_file}').then(m=>console.log(JSON.stringify({{cols:m.meta.cols,rows:m.meta.rows,cell:m.meta.cell||'text'}})))"])
    return json.loads(out.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--piece", help="library slug (see search.py)")
    src.add_argument("--file", help="a piece file you wrote (imports '../lib/kit.js' / '../lib/scene.js')")
    src.add_argument("--image", help="a picture to turn into halftone / character art")
    src.add_argument("--where", help="print the path of a library piece file (to read it as a template)")
    ap.add_argument("--look", default="original", choices=LOOKS)
    ap.add_argument("--aspect", default="9:16", choices=SIZES)
    ap.add_argument("--fit", default="auto", choices=("auto", "cover", "contain"))
    ap.add_argument("--t", type=float, default=3.0, help="moment of the piece to capture, in seconds")
    ap.add_argument("--bg", default="#09090b")
    ap.add_argument("--out")
    ap.add_argument("--preview", help="also write a half-size copy for a cheap look")
    a = ap.parse_args()
    if a.where:
        print(os.path.join(ENGINE, "pieces", a.where + ".js"))
        return
    if not a.out:
        sys.exit("--out is required")

    W, H = SIZES[a.aspect]
    with tempfile.TemporaryDirectory() as tmp:
        if a.piece:
            pf = os.path.join(ENGINE, "pieces", a.piece + ".js")
            if not os.path.exists(pf):
                sys.exit(f"no piece named {a.piece}; run search.py")
        elif a.file:
            pf = localize(os.path.abspath(a.file), tmp)
        else:
            pf = image_piece(a.image, a.aspect, tmp)
        fit = a.fit
        if fit == "auto":
            m = piece_meta(pf)
            cell_h = 1.0 if m["cell"] == "square" else 1 / 0.602
            pa, ca = m["cols"] / (m["rows"] * cell_h), W / H
            fit = "cover" if max(pa, ca) / min(pa, ca) < 1.3 else "contain"
        prefix = os.path.join(tmp, "frame")
        run(["node", os.path.join(HERE, "shim_render.mjs"), ENGINE, "file://" + pf if not pf.startswith("file://") else pf,
             str(a.t), a.look, str(W), str(H), fit, a.bg, prefix])
        sys.path.insert(0, HERE)
        from compose import compose
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
        compose(prefix, a.out)
    if a.preview:
        from PIL import Image
        im = Image.open(a.out)
        im.resize((im.width // 2, im.height // 2), Image.LANCZOS).save(a.preview)
    print(f"ok: {a.out} | {W}x{H} | look {a.look} | fit {fit}")


if __name__ == "__main__":
    main()
