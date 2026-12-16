"""aart: a small engine for still ASCII / halftone art.

Pipeline:  paint a small RGB picture  ->  balance tones  ->  fit a palette to it
           ->  draw every cell in a "look" (dots, ascii, braille, dither, ...).

The picture is tiny on purpose (about 108-192 px on its long side): each pixel
becomes one big, readable cell, which is what makes the result read as art.
"""
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ───────────────────────────── colour ─────────────────────────────
def hex2rgb(c):
    if isinstance(c, str):
        c = c.lstrip("#")
        return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.float32)
    return np.asarray(c, np.float32)


def mix(a, b, t):
    a, b = hex2rgb(a) if isinstance(a, str) else a, hex2rgb(b) if isinstance(b, str) else b
    t = np.asarray(t, np.float32)
    if t.ndim:
        t = t[..., None]
    return a * (1 - t) + b * t


def ramp(stops, t):
    """Colour gradient: stops = [(pos, '#hex'), ...], t scalar or array in 0..1."""
    t = np.clip(np.asarray(t, np.float32), 0, 1)
    pos = np.array([p for p, _ in stops], np.float32)
    cols = np.stack([hex2rgb(c) for _, c in stops])
    return np.stack([np.interp(t, pos, cols[:, k]) for k in range(3)], -1).astype(np.float32)


def lum(rgb):
    return (rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722) / 255.0


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


# ───────────────────────────── noise ─────────────────────────────
def _hash(ix, iy, seed):
    h = np.sin(ix * 127.1 + iy * 311.7 + seed * 74.7) * 43758.5453
    return h - np.floor(h)


def noise(x, y, seed=0):
    ix, iy = np.floor(x), np.floor(y)
    fx, fy = x - ix, y - iy
    ux, uy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b, c, d = _hash(ix, iy, seed), _hash(ix + 1, iy, seed), _hash(ix, iy + 1, seed), _hash(ix + 1, iy + 1, seed)
    return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy


def fbm(x, y, octaves=4, seed=0):
    v, amp, f, norm = 0.0, 0.5, 1.0, 0.0
    for o in range(octaves):
        v = v + amp * noise(x * f, y * f, seed + o * 13)
        norm += amp
        amp *= 0.5
        f *= 2.0
    return v / norm


def rand(i, seed=0):
    """Deterministic 0..1 per index (array or int)."""
    h = np.sin(np.asarray(i, np.float64) * 91.17 + seed * 13.7) * 43758.5453
    return h - np.floor(h)


# ───────────────────────────── canvas ─────────────────────────────
class Canvas:
    """An RGB painting with a region mask. Coordinates are pixels, y down.
    Every painter takes a colour (hex or rgb or an (h, w, 3) array), an
    optional mask id `m` to tag the region, an opacity `a` and `only` to limit
    painting to one or more mask ids."""

    def __init__(self, w, h, bg="#000000"):
        self.w, self.h = w, h
        self.rgb = np.broadcast_to(hex2rgb(bg), (h, w, 3)).astype(np.float32).copy()
        self.mask = np.zeros((h, w), np.uint8)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        self.X, self.Y = xx + 0.5, yy + 0.5

    def copy(self):
        c = Canvas.__new__(Canvas)
        c.w, c.h, c.X, c.Y = self.w, self.h, self.X, self.Y
        c.rgb, c.mask = self.rgb.copy(), self.mask.copy()
        return c

    # core: blend colour by an alpha field
    def paint(self, alpha, c, m=None, a=1.0, only=None):
        al = np.clip(np.asarray(alpha, np.float32) * a, 0, 1)
        if al.ndim == 0:
            al = np.full((self.h, self.w), float(al), np.float32)
        if only is not None:
            ok = np.isin(self.mask, np.atleast_1d(only))
            al = al * ok
        col = hex2rgb(c) if isinstance(c, str) or np.ndim(c) == 1 else np.asarray(c, np.float32)
        self.rgb += (col - self.rgb) * al[..., None]
        if m is not None:
            self.mask[al > 0.5] = m
        return self

    def fill(self, fn, m=None):
        """fn(X, Y) -> (h, w, 3) colours for the whole picture."""
        return self.paint(1.0, fn(self.X, self.Y), m)

    def sky(self, stops, y0=0, y1=None, m=None):
        y1 = self.h if y1 is None else y1
        t = (self.Y - y0) / max(1e-6, y1 - y0)
        inside = (self.Y >= y0) & (self.Y <= y1)
        return self.paint(inside, ramp(stops, t), m)

    def rect(self, x0, y0, x1, y1, c, m=None, a=1.0, only=None):
        sel = (self.X >= x0) & (self.X < x1) & (self.Y >= y0) & (self.Y < y1)
        return self.paint(sel, c, m, a, only)

    def ellipse(self, cx, cy, rx, ry, c, m=None, a=1.0, only=None, soft=0.0):
        d = np.hypot((self.X - cx) / rx, (self.Y - cy) / ry)
        al = (d <= 1).astype(np.float32) if soft <= 0 else 1 - smoothstep(1 - soft, 1 + soft, d)
        return self.paint(al, c, m, a, only)

    def poly(self, pts, c, m=None, a=1.0, only=None):
        x, y, inside = self.X, self.Y, np.zeros((self.h, self.w), bool)
        n = len(pts)
        for i in range(n):
            (x1, y1), (x2, y2) = pts[i], pts[i - 1]
            cond = (y1 > y) != (y2 > y)
            xin = (x2 - x1) * (y - y1) / ((y2 - y1) + 1e-9) + x1
            inside ^= cond & (x < xin)
        return self.paint(inside, c, m, a, only)

    def line(self, x0, y0, x1, y1, c, w=1.0, m=None, a=1.0, only=None):
        px, py = self.X - x0, self.Y - y0
        bx, by = x1 - x0, y1 - y0
        h = np.clip((px * bx + py * by) / (bx * bx + by * by + 1e-9), 0, 1)
        d = np.hypot(px - bx * h, py - by * h)
        return self.paint(1 - smoothstep(w / 2 - 0.35, w / 2 + 0.35, d), c, m, a, only)

    def glow(self, cx, cy, r, spread, c, a=0.6, only=None):
        d = np.hypot(self.X - cx, self.Y - cy)
        al = np.where(d <= r, 1.0, a * np.clip(1 - (d - r) / spread, 0, 1) ** 1.6)
        return self.paint(al, c, None, 1.0, only)

    def ridge(self, base, amp, top, bot, f=3.0, seed=1, depth=20, m=None, shape=None):
        """Hills: crest y per column from noise (base, amp as fractions of h). Returns crest."""
        u = (np.arange(self.w) + 0.5) / self.w
        n = shape(u) if shape else fbm(u * f, np.full_like(u, seed * 0.37), 4, seed) * 1.6 - 0.5 + np.sin(u * 7 + seed) * 0.15
        crest = (base - amp * n) * self.h
        below = self.Y >= crest[None, :]
        t = np.clip((self.Y - crest[None, :]) / depth, 0, 1)
        self.paint(below, mix(hex2rgb(top), hex2rgb(bot), t), m)
        return crest

    def reflect(self, y0, y1, tint, amount=0.35, m=None, wobble=0.0, seed=3):
        """Mirror the rows above y0 into y0..y1 (water, wet ground), tinted."""
        y0i, y1i = int(y0), int(min(self.h, y1))
        src = self.rgb.copy()
        t = hex2rgb(tint)
        for y in range(y0i, y1i):
            sy = int(round(2 * y0 - y - 1))
            if sy < 0:
                continue
            row = src[sy]
            if wobble:
                shift = (fbm(np.arange(self.w) / 6.0, np.full(self.w, y / 2.0), 2, seed) - 0.5) * wobble * 2
                idx = np.clip(np.round(np.arange(self.w) + shift).astype(int), 0, self.w - 1)
                row = row[idx]
            k = min(1.0, amount + (y - y0) / max(1, y1 - y0) * 0.25)
            self.rgb[y] = row * (1 - k) + t * k
            if m is not None:
                self.mask[y] = m
        return self

    def stars(self, n=90, y1=None, c="#fff8e8", c2="#c8d4ff", only=None, seed=5):
        y1 = self.h * 0.5 if y1 is None else y1
        i = np.arange(n)
        xs, ys = rand(i, seed) * self.w, rand(i, seed + 3) * y1
        for k in range(n):
            x, y = int(xs[k]), int(ys[k])
            if only is not None and self.mask[y, x] not in np.atleast_1d(only):
                continue
            self.rgb[y, x] = hex2rgb(c if k % 3 else c2)
        return self

    def windows(self, x0, y0, x1, y1, lit="#ffd27a", dark="#2a2230", gx=3, gy=3, on=0.6, seed=1, w=1, h=1):
        for y in range(int(y0), int(y1) - h + 1, gy):
            for x in range(int(x0), int(x1) - w + 1, gx):
                r = rand(x * 31 + y * 17, seed)
                self.rect(x, y, x + w, y + h, lit if r < on else dark)
        return self

    def tree(self, x, y, r, dark="#2e4a24", light="#6f9a3a", trunk="#3a2a1e", seed=1, m=None):
        self.rect(x - max(1, r * 0.12), y - r * 0.9, x + max(1, r * 0.12) + 1, y + 1, trunk, m)
        for k in range(7):
            ox, oy = (rand(k, seed) - 0.5) * r * 1.1, -r * (0.9 + rand(k, seed + 1) * 0.9)
            rr = r * (0.45 + rand(k, seed + 2) * 0.35)
            self.ellipse(x + ox, y + oy, rr, rr * 0.85, dark, m)
            self.ellipse(x + ox - rr * 0.25, y + oy - rr * 0.25, rr * 0.55, rr * 0.45, light, m, a=0.8)
        return self

    def pine(self, x, y, h, c="#1e3020", m=None):
        return self.poly([(x, y - h), (x - h * 0.28, y), (x + h * 0.28, y)], c, m)

    def person(self, x, y, h=10, body="#2a2a3a", head="#e8c8a0", m=None):
        self.ellipse(x, y - h * 0.88, h * 0.11, h * 0.11, head, m)
        self.rect(x - h * 0.13, y - h * 0.76, x + h * 0.13, y - h * 0.35, body, m)
        self.line(x - h * 0.06, y - h * 0.36, x - h * 0.1, y, body, max(1, h * 0.09), m)
        self.line(x + h * 0.06, y - h * 0.36, x + h * 0.1, y, body, max(1, h * 0.09), m)
        return self

    def mist(self, y0, y1, c="#ffffff", a=0.4, scale=18, seed=3, only=None):
        n = fbm(self.X / scale, self.Y / (scale * 0.35), 3, seed)
        band = smoothstep(y0, (y0 + y1) / 2, self.Y) * (1 - smoothstep((y0 + y1) / 2, y1, self.Y))
        return self.paint(smoothstep(0.42, 0.72, n) * band, c, None, a, only)

    def rain(self, n=200, c="#b8c8e8", length=4, slant=0.2, a=0.5, seed=11, only=None):
        i = np.arange(n)
        xs, ys = rand(i, seed) * (self.w + 20) - 10, rand(i, seed + 1) * self.h
        for k in range(n):
            self.line(xs[k], ys[k], xs[k] + slant * length, ys[k] + length, c, 1, None, a * (0.5 + 0.5 * rand(k, seed + 2)), only)
        return self

    def snow(self, n=200, c="#ffffff", a=0.85, seed=7, only=None):
        i = np.arange(n)
        xs, ys = (rand(i, seed) * self.w).astype(int), (rand(i, seed + 1) * self.h).astype(int)
        for k in range(n):
            if only is not None and self.mask[ys[k], xs[k]] not in np.atleast_1d(only):
                continue
            self.rgb[ys[k], xs[k]] += (hex2rgb(c) - self.rgb[ys[k], xs[k]]) * a
        return self


# ───────────────────────────── encode ─────────────────────────────
def balance(rgb, k=0.3):
    """Spread tones: blend each pixel's brightness toward its rank (histogram eq.)."""
    Y = lum(rgb)
    flat = np.sort(Y[::2, ::2].ravel())
    rank = np.searchsorted(flat, Y) / max(1, len(flat))
    want = Y * (1 - k) + (0.05 + rank * 0.9) * k
    f = np.where(Y > 0.002, want / np.maximum(Y, 1e-4), 1.0)
    return np.clip(rgb * f[..., None], 0, 255)


def fit_palette(rgb, n=52, extras=()):
    """Median cut: up to n colours that cover the picture, plus extras."""
    px = rgb[::2, ::2].reshape(-1, 3).astype(np.float32)
    boxes = [px]
    while len(boxes) < n:
        scores = [((b.max(0) - b.min(0)).max() * len(b)) if len(b) > 1 else -1 for b in boxes]
        i = int(np.argmax(scores))
        if scores[i] <= 0:
            break
        b = boxes.pop(i)
        ch = int(np.argmax(b.max(0) - b.min(0)))
        b = b[np.argsort(b[:, ch])]
        boxes += [b[: len(b) // 2], b[len(b) // 2:]]
    pal = [b.mean(0) for b in boxes if len(b)]
    for e in extras:
        e = hex2rgb(e)
        if min(np.abs(np.array(pal) - e).sum(1)) > 24:
            pal.append(e)
    return np.array(pal, np.float32)


def quantize(rgb, pal):
    flat = rgb.reshape(-1, 3)
    w = np.array([0.3, 0.59, 0.11], np.float32)
    out = np.empty(len(flat), np.int32)
    for s in range(0, len(flat), 65536):
        d = (((flat[s:s + 65536, None, :] - pal[None]) ** 2) * w).sum(-1)
        out[s:s + 65536] = d.argmin(1)
    return out.reshape(rgb.shape[:2])


def brighten(c, k):
    """Push a colour toward full brightness keeping its hue (k=1: max channel 255)."""
    mx = np.maximum(c.max(-1, keepdims=True), 1)
    return np.clip(c * ((255 / mx) * k + (1 - k)), 0, 255)


def stretch(v, lo=0.03, hi=0.985, gamma=1.0, keep=None):
    ref = v[keep] if keep is not None and keep.sum() > 50 else v
    a, b = np.quantile(ref, lo), np.quantile(ref, hi)
    return np.clip((v - a) / max(1e-4, b - a), 0, 1) ** gamma


def knockout_mask(grid, mode="auto"):
    """Large flat bright or very dark backgrounds (white sky, studio backdrop, black void) become empty
    space, so the subject reads as a silhouette. auto: only when such a background covers > 12%."""
    if mode == "off":
        return np.zeros(grid.shape[:2], bool)
    from scipy import ndimage
    L = lum(grid)
    mx, mn = grid.max(-1), grid.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1)
    tex = ndimage.generic_filter(L, np.std, size=3)
    bright = (L > 0.8) & (sat < 0.14) & (tex < 0.05)
    dark = (L < 0.04) & (tex < 0.02)
    out = np.zeros_like(bright)
    for cand in (bright, dark):
        lab, n = ndimage.label(cand)
        if n == 0:
            continue
        sizes = ndimage.sum(cand, lab, range(1, n + 1))
        big = np.isin(lab, 1 + np.where(sizes > cand.size * 0.04)[0])  # connected, large regions only
        if mode == "on" or big.mean() > 0.12:
            out |= big
    if not out.any():
        return out
    out = ndimage.binary_opening(out, iterations=1, border_value=1)
    # grow into the soft halo of near-background pixels along silhouettes
    loose = ((L > 0.62) & (sat < 0.22)) if out.mean() and L[out].mean() > 0.5 else (L < 0.1)
    for _ in range(3):
        out = out | (ndimage.binary_dilation(out) & loose)
    return out


# ───────────────────────────── looks ─────────────────────────────
FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
         "/Library/Fonts/Menlo.ttc",
         "/System/Library/Fonts/Menlo.ttc", "C:/Windows/Fonts/consola.ttf"]
CHARSETS = {
    "ascii": " .:-=+*#%@",
    "dense": " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$",
    "blocks": " ░▒▓█",
    "numbers": " 1723456890",
    "binary": " 01",
    "letters": " ilrcvxzunoaeskhdbqpgwmXZWM",
    "lines": " .-~=≡",
}
SQUARE_LOOKS = ("dots", "squares", "dither")
TEXT_LOOKS = tuple(CHARSETS) + ("braille",)
LOOKS = SQUARE_LOOKS + TEXT_LOOKS
CELL_W = 0.602  # monospace advance / font size
B4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16


def _font(size):
    for p in FONTS:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _glyphs(chars, cw, ch):
    f = _font(max(6, round(ch * 0.98)))
    out = []
    for c in chars:
        im = Image.new("L", (cw, ch), 0)
        ImageDraw.Draw(im).text((cw / 2, ch / 2), c, fill=255, font=f, anchor="mm")
        out.append(np.asarray(im, np.float32) / 255)
    return np.stack(out)


def _ink_ramp(chars, cw, ch, levels=24):
    """Sort characters by measured ink, keep evenly spaced distinct levels."""
    g = _glyphs(chars, cw, ch)
    ink = g.mean((1, 2))
    order = np.argsort(ink, kind="stable")
    top, keep, last = ink.max(), [], -1.0
    for i in order:
        if ink[i] == 0 or ink[i] - last >= top / levels:
            keep.append(i)
            last = ink[i]
    return g[keep]


def _disc(cell, r, ss=4):
    yy, xx = np.mgrid[0:cell * ss, 0:cell * ss]
    d = np.hypot((xx + 0.5) / ss - cell / 2, (yy + 0.5) / ss - cell / 2)
    return (d <= r).reshape(cell, ss, cell, ss).mean((1, 3)).astype(np.float32)


def _stamp(stamps, idx, col, bg):
    """Compose per-cell stamps (L, ch, cw) chosen by idx (rows, cols) in colours col."""
    a = stamps[idx][..., None]
    rows, cols = idx.shape
    ch, cw = stamps.shape[1:]
    out = bg + (col[:, :, None, None, :] - bg) * a
    return out.transpose(0, 2, 1, 3, 4).reshape(rows * ch, cols * cw, 3)


def _stamp_tint(stamps, idx, col, bg, tint):
    """Like _stamp, but each cell's background is a faint wash of its own colour."""
    a = stamps[idx][..., None]
    rows, cols = idx.shape
    ch, cw = stamps.shape[1:]
    tint = np.asarray(tint, np.float32)
    tint = tint[..., None] if tint.ndim == 2 else tint
    under = (bg + col * tint)[:, :, None, None, :]
    out = under + (col[:, :, None, None, :] - under) * a
    return out.transpose(0, 2, 1, 3, 4).reshape(rows * ch, cols * cw, 3)


def _resize(rgb, w, h):
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    return np.asarray(im.resize((w, h), Image.BOX if w < rgb.shape[1] else Image.LANCZOS), np.float32)


def render(picture, look="ascii", size=(1080, 1920), bg="#09090b", n_colors=52, extras=(), balance_k=0.3,
           contrast=0.0, knockout="off"):
    """picture: (h, w, 3) float RGB 0..255 (a Canvas.rgb or an image). Returns a PIL image."""
    W, H = size
    bgc = hex2rgb(bg)
    pic = balance(picture, balance_k) if balance_k else picture.astype(np.float32)
    if look in SQUARE_LOOKS:
        h, w = pic.shape[:2]
        cell = max(3, min(W // w, H // h))
        cols, rows = W // cell, H // cell
        grid = _resize(pic, cols, rows) if (cols, rows) != (w, h) else pic
    else:
        cw = max(5, round(W / pic.shape[1]))
        ch = max(8, round(cw / CELL_W))
        cols, rows = W // cw, H // ch
        if look == "braille":
            grid = _resize(pic, cols * 2, rows * 4)
        else:
            grid = _resize(pic, cols, rows)
    ko = knockout_mask(grid, knockout)
    pal = fit_palette(grid[~ko] [None] if ko.any() and (~ko).sum() > 100 else grid, n_colors, extras)
    q = quantize(grid, pal)
    colour = pal[q]
    # brightness that also credits strong colour (a vivid red is "bright" to the eye, not dark)
    v = stretch(lum(grid) * 0.65 + grid.max(-1) / 255 * 0.35, gamma=1.0 + contrast, keep=~ko)
    v[ko] = 0
    if look in TEXT_LOOKS:  # characters need more contrast than dots: darks fall away, lights pop
        v = v * 0.4 + smoothstep(0.1, 0.95, v) * 0.6

    if look in ("dots", "squares"):
        sizes = np.array([0.2, 0.5, 0.85, 1.32]) * 0.5 * cell * 0.7
        t = v ** 0.85 * len(sizes) - 0.5
        lvl = np.floor(t).astype(int)
        frac = t - lvl
        thr = np.tile(B4, (rows // 4 + 1, cols // 4 + 1))[:rows, :cols]
        lvl = np.where(frac > thr, lvl + 1, lvl)
        lvl = np.where(v <= 1e-3, -1, np.clip(lvl, -1, len(sizes) - 1))
        if look == "dots":
            stamps = np.stack([np.zeros((cell, cell), np.float32)] + [_disc(cell, r) for r in sizes])
        else:
            stamps = np.zeros((len(sizes) + 1, cell, cell), np.float32)
            for i, r in enumerate(sizes):
                a0, a1 = int(round(cell / 2 - r)), int(round(cell / 2 + r))
                stamps[i + 1, a0:a1, a0:a1] = 1
        img = _stamp(stamps, lvl + 1, brighten(colour, 0.85), bgc)
        cw = chh = cell
    elif look == "dither":
        sub = 2
        vv = np.repeat(np.repeat(v, sub, 0), sub, 1)
        cc = np.repeat(np.repeat(brighten(colour, 0.85), sub, 0), sub, 1)
        th = np.tile(B4, (vv.shape[0] // 4 + 1, vv.shape[1] // 4 + 1))[:vv.shape[0], :vv.shape[1]]
        on = vv ** 1.1 > th
        px = cell // sub
        stamps = np.stack([np.zeros((px, px), np.float32), np.ones((px, px), np.float32)])
        img = _stamp(stamps, on.astype(int), cc, bgc)
        cw = chh = px * sub
    elif look == "braille":
        L = v.reshape(rows, 4, cols, 2)
        bits = (L ** 0.6 > B4[:4, :2][None, :, None, :] * 0.85 + 0.02).astype(int)
        weights = 1 << (np.arange(4)[:, None] * 2 + np.arange(2)[None, :])
        idx = (bits * weights[None, :, None, :]).sum((1, 3))
        col = brighten(colour.reshape(rows, 4, cols, 2, 3).mean((1, 3)), 0.95)
        dots = [[cw * 0.32, cw * 0.66], [ch * (0.14 + 0.24 * r) for r in range(4)]]
        rad = max(1.0, cw * 0.17)
        yy, xx = np.mgrid[0:ch, 0:cw]
        sub = [((xx + 0.5 - dots[0][c]) ** 2 + (yy + 0.5 - dots[1][r]) ** 2 <= rad * rad).astype(np.float32)
               for r in range(4) for c in range(2)]
        stamps = np.zeros((256, ch, cw), np.float32)
        for p in range(256):
            for b in range(8):
                if p >> b & 1:
                    stamps[p] = np.maximum(stamps[p], sub[b])
        img = _stamp_tint(stamps, idx, col, bgc, 0.22 * v.reshape(rows, 4, cols, 2).mean((1, 3)) ** 1.2)
        chh = ch
    else:
        stamps = _ink_ramp(CHARSETS[look], cw, ch)
        n = len(stamps)
        idx = np.clip(np.round(v * (n - 1)), 0, n - 1).astype(int)
        if look in ("ascii", "dense"):  # outlines: | - / \ along strong edges, like hand-made ASCII art
            from scipy import ndimage
            gy, gx = np.gradient(ndimage.gaussian_filter(v, 0.7))
            mag = np.hypot(gx, gy)
            edge = (mag > 0.14) & (v > 0.2)
            ax, ay = np.abs(gx), np.abs(gy)
            e = np.where(ax > 2 * ay, 0, np.where(ay > 2 * ax, 1, np.where(gx * gy > 0, 2, 3)))
            stamps = np.concatenate([stamps, _glyphs("|-/\\", cw, ch)])
            idx = np.where(edge, n + e, idx)
        col = brighten(colour, 1.0)
        g_ = col.mean(-1, keepdims=True)
        col = np.clip(g_ + (col - g_) * 1.3, 0, 255) * (0.9 + 0.1 * v[..., None])
        img = _stamp_tint(stamps, idx, col, bgc, 0.22 * v ** 1.2)  # a soft wash of colour behind bright cells
        chh = ch

    canvas = np.broadcast_to(bgc, (H, W, 3)).copy()
    ih, iw = img.shape[:2]
    oy, ox = (H - ih) // 2, (W - iw) // 2
    canvas[oy:oy + ih, ox:ox + iw] = img
    return Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))


# picture grids per aspect (long side ~192 cells)
GRIDS = {"9:16": (108, 192), "1:1": (144, 144), "4:5": (128, 160), "16:9": (192, 108)}
SIZES = {"9:16": (1080, 1920), "1:1": (1080, 1080), "4:5": (1080, 1350), "16:9": (1920, 1080)}


def load_image(path, aspect, detail=1.0):
    w, h = GRIDS[aspect]
    w, h = int(w * detail), int(h * detail)
    im = Image.open(path).convert("RGB")
    sw, sh = im.size
    t = w / h
    if sw / sh > t:
        nw = int(sh * t)
        im = im.crop(((sw - nw) // 2, 0, (sw - nw) // 2 + nw, sh))
    else:
        nh = int(sw / t)
        im = im.crop((0, (sh - nh) // 2, sw, (sh - nh) // 2 + nh))
    from PIL import ImageFilter
    big = im.resize((w * 4, h * 4), Image.LANCZOS).filter(ImageFilter.UnsharpMask(radius=3, percent=90, threshold=2))
    a = np.asarray(big.resize((w, h), Image.LANCZOS), np.float32)
    g = a.mean(-1, keepdims=True)
    return np.clip(g + (a - g) * 1.3, 0, 255)  # photos read better a little more saturated
