#!/usr/bin/env python3
"""Turn shim output (<prefix>.rgba + <prefix>.json) into a PNG: pixels first, glyphs on top."""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/System/Library/Fonts/Menlo.ttc", "C:/Windows/Fonts/consola.ttf"]


def font_path():
    import os
    for p in FONTS:
        if os.path.exists(p):
            return p
    return None


def compose(prefix, out):
    meta = json.load(open(prefix + ".json"))
    w, h = meta["w"], meta["h"]
    a = np.frombuffer(open(prefix + ".rgba", "rb").read(), np.uint8).reshape(h, w, 4).astype(float) / 255
    rgb = a[..., :3] * a[..., 3:4]  # pre-filled background is opaque; anything else over black
    im = Image.fromarray((rgb * 255).astype(np.uint8), "RGB")
    if meta["texts"]:
        d = ImageDraw.Draw(im)
        fp, cache = font_path(), {}
        for g, x, y, px, col in meta["texts"]:
            size = max(4, round(px))
            f = cache.get(size) or cache.setdefault(size, ImageFont.truetype(fp, size) if fp else ImageFont.load_default())
            d.text((x, y), g, fill=col, font=f, anchor="lm")
    im.save(out, optimize=True)
    return out


if __name__ == "__main__":
    print(compose(sys.argv[1], sys.argv[2]))
