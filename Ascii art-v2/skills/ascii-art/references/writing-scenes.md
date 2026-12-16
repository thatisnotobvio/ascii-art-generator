# Writing a scene

A scene is a Python file with `scene(cv)`. It paints onto `cv`, a small `aart.Canvas`, and can optionally return encode options. The engine does everything else.

```python
"""One line describing the scene (shown by --list-presets)."""
import numpy as np
from aart import fbm, hex2rgb, mix, ramp, smoothstep

SKY, HILL, WATER = 1, 2, 3          # mask ids for regions

def scene(cv):
    w, h, X, Y = cv.w, cv.h, cv.X, cv.Y      # X, Y: pixel-centre grids
    s = min(w, h) / 108                       # scale sizes by the short side
    horizon = h * 0.6
    cv.sky([(0, "#1d2350"), (0.7, "#e88a7a"), (1, "#ffd6a0")], 0, horizon, SKY)
    cv.glow(w * 0.6, h * 0.42, 5 * s, 40 * s, "#fff0c8", 0.7)
    cv.ridge(0.58, 0.15, "#3a3050", "#5a4a6a", f=3, seed=4, depth=20 * s, m=HILL)
    cv.reflect(horizon, h, "#1a1e3a", amount=0.3, m=WATER, wobble=1.2 * s)
    return {"n": 52, "balance": 0.28}       # palette size, tone balance (optional)
```
Open the two presets in `SKILL_DIR/presets/` only if you need a fuller example. `mountain_lake.py` is about 40 lines; `neon_street.py` shows per-pixel perspective work.

## Grid
`cv` is sized for the aspect: 108×192 (9:16), 144×144 (1:1), 128×160 (4:5) or 192×108 (16:9), adjusted by `--detail`. Place things by fractions of `w` and `h`, and size them with `s`, so the scene works at every aspect.

## Canvas painters
Every painter takes a colour (a hex string, an rgb array or an `(h, w, 3)` array), plus `m=` to tag a mask id, `a=` for opacity and `only=` to limit painting to a mask id or list of ids.

- **Any shape**: `paint(alpha, colour)`. Alpha is a 0..1 or boolean array, which you can build from X, Y and noise.
- **Gradients and fills**: `fill(fn)`, `sky(stops, y0, y1)`
- **Shapes**: `rect(x0, y0, x1, y1, c)`, `ellipse(cx, cy, rx, ry, c, soft=0)`, `poly([(x, y), ...], c)`, `line(x0, y0, x1, y1, c, w)`
- **Light**: `glow(cx, cy, r, spread, c, a)`
- **Land and water**: `ridge(base, amp, top, bot, f, seed, depth)` (base and amp are fractions of h; returns the crest), `reflect(y0, y1, tint, amount, wobble)`
- **Things**: `stars`, `windows`, `tree`, `pine`, `person`
- **Weather**: `mist`, `rain`, `snow`
- **From aart**: `fbm(x, y, octaves, seed)`, `noise`, `ramp(stops, t)`, `mix(a, b, t)`, `smoothstep`, `rand(i, seed)`

## What makes it look good
- **Paint like a small painting**: gradient skies, haze toward the horizon, one clear light source with `glow`, and reflections on water or wet ground.
- **Strong silhouettes**: the subject should be at least 15–25 px tall and sit against a lighter or darker area.
- **Limited colour**: two or three hues plus an accent. Avoid large pure-black areas, because dark cells disappear in dots and ASCII.
- **Noise-varied fills**, using `fbm`, instead of flat colour blocks.
- **Length**: 30–90 lines. Don't print it in chat.
