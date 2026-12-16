"""Neon street: a rain-soaked street at night in one-point perspective, a lone figure under an umbrella."""
import numpy as np
from aart import fbm, hex2rgb, mix, smoothstep

SKY, WALL, FLOOR, SIGN, FIG = 1, 2, 3, 4, 5


def scene(cv):
    w, h, X, Y = cv.w, cv.h, cv.X, cv.Y
    s = min(w, h) / 108                       # scale everything by the short side
    vx, vy = w * 0.5, h * 0.48
    dx, dy = X - vx, Y - vy
    ax = np.abs(dx) + 0.01
    floor = (dy > 0) & (ax < 0.6 * dy + 2 * s)
    sky = (dy < 0) & (ax < 0.2 * -dy + 1.5 * s)
    wall = ~(floor | sky)
    fog = 1 - np.clip(ax / (w * 0.5), 0, 1)

    # sky slit, wet floor, facades with windows laid out in perspective
    cv.paint(sky, mix("#140c2e", "#7a3a7e", np.clip(Y / vy, 0, 1) ** 1.6), SKY)
    wet = fbm(X / (6 * s), Y / (3 * s), 3, 4)
    cv.paint(floor, mix(mix("#0a0912", "#2a1e3e", wet * 0.6), hex2rgb("#6a3a72"), fog ** 3 * 0.9), FLOOR)
    z, v = 40 * s / ax, dy / ax
    zs, vs = z * 6, v * 8
    inwin = (zs % 1 > 0.28) & (zs % 1 < 0.72) & (vs % 1 > 0.3) & (vs % 1 < 0.78) & (v > -2.6) & (v < 0.6)
    hsh = np.abs(np.sin(np.floor(zs) * 12.9 + np.floor(vs) * 78.2 + np.sign(dx) * 3.1) * 43758.5) % 1
    base = mix(mix("#08070f", "#1c1834", fbm(X / (9 * s), Y / (9 * s), 2, 2) * 0.5 + 0.2), hex2rgb("#5e3a74"), fog ** 2 * 0.8)
    lit = np.where((hsh > 0.9)[..., None], hex2rgb("#6ad8ec"), hex2rgb("#ffb862"))
    winc = np.where((hsh > 0.5)[..., None], lit * (1 - fog[..., None] * 0.5) + base * fog[..., None] * 0.5, base * 0.65)
    cv.paint(wall, np.where(inwin[..., None], winc, base), WALL)
    cv.paint(wall & (np.abs(vs % 1 - 0.1) < 0.05) & (v < 0.6), "#3a2e5a", a=0.6)
    cv.glow(vx, vy - 2 * s, 3 * s, 26 * s, "#d88ac8", 0.55)

    # neon signs (fractions of the frame): near ones big, far ones small
    signs = [(0.04, 0.18, 0.18, 0.50, "#ff3aa0"), (0.82, 0.24, 0.96, 0.46, "#2ae8ff"), (0.24, 0.30, 0.31, 0.39, "#8aff6a"),
             (0.37, 0.375, 0.42, 0.44, "#ffa63a"), (0.59, 0.385, 0.63, 0.45, "#ff5ae0"), (0.69, 0.33, 0.74, 0.41, "#ffe24a")]
    for x0, y0, x1, y1, c in signs:
        x0, x1, y0, y1 = x0 * w, x1 * w, y0 * h, y1 * h
        sw, sh_, cx, cy = x1 - x0, y1 - y0, (x0 + x1) / 2, (y0 + y1) / 2
        cv.glow(cx, cy, max(sw, sh_) * 0.25, max(sw, sh_) * 0.9, c, 0.5)
        cv.rect(x0, y0, x1, y1, "#100816", SIGN)
        tube = mix(c, "#ffffff", 0.45)
        t = max(1, s)
        for r in [(x0, y0, x1, y0 + t), (x0, y1 - t, x1, y1), (x0, y0, x0 + t, y1), (x1 - t, y0, x1, y1)]:
            cv.rect(*r, tube, SIGN)
        band = max(3, round(sh_ / 6))
        inner = (X > x0 + 2 * t) & (X < x1 - 2 * t) & (Y > y0 + 2 * t) & (Y < y1 - 2 * t)
        strokes = inner & (((Y - y0) % band < t) | (fbm(X * 0.9 / t, np.floor((Y - y0) / band) * 3.0, 1, int(x0)) > 0.55))
        cv.paint(strokes, tube, SIGN)
        # reflection: a broken vertical smear on the wet floor
        across = np.exp(-(((X - cx) / (sw * 0.28)) ** 2))
        along = np.clip((Y - (y1 + (y1 - vy) * 0.4)) / (30 * s), 0, 1)
        streak = np.clip(fbm(X / (1.5 * s), Y / (6 * s), 3, 7) * 2.2 - 0.7, 0, 1)
        cv.paint(across * along * streak * 0.55, c, only=FLOOR)

    # cables across the sky
    for yf, sag in [(0.07, 0.03), (0.135, 0.02), (0.21, 0.025)]:
        cy_ = (yf + sag * (1 - ((X - vx) / vx) ** 2)) * h
        cv.paint(np.abs(Y - cy_) < 0.6 * s, "#05040a")

    # the figure under an umbrella, rim-lit by the signs
    fx, fy, k = w * 0.52, h * 0.78, s * 1.0
    cv.ellipse(fx, fy - 12 * k, 4 * k, 9 * k, "#06050b", FIG)
    cv.line(fx - 2 * k, fy - 4 * k, fx - 3 * k, fy + 6 * k, "#06050b", 2 * k, FIG)
    cv.line(fx + 2 * k, fy - 4 * k, fx + 3 * k, fy + 6 * k, "#06050b", 2 * k, FIG)
    dome = (np.hypot((X - fx) / (14 * k), (Y - (fy - 18 * k)) / (7 * k)) <= 1) & (Y < fy - 17 * k)
    cv.paint(dome, "#0a0812", FIG)
    rim = dome & ~(np.hypot((X - fx) / (13 * k), (Y - (fy - 17 * k)) / (6 * k)) <= 1)
    cv.paint(rim & (X < fx), "#ff6ac0")
    cv.paint(rim & (X >= fx), "#6ad8ec")
    cv.line(fx, fy - 24 * k, fx, fy - 12 * k, "#1a1424", max(1, k))
    cv.ellipse(fx, fy + 7 * k, 14 * k, 2 * k, "#14081a", a=0.75)

    cv.rain(n=int(w * h / 130), c="#c8d4f0", length=4 * s, slant=0.18, a=0.4)
    return {"n": 56, "balance": 0.28}
