"""Mountain lake at sunrise: layered peaks in haze, a mirror lake, pines on the shore, mist on the water."""
import numpy as np
from aart import fbm, hex2rgb, mix, smoothstep

SKY, FAR, MID, NEAR, WATER, SHORE = 1, 2, 3, 4, 5, 6


def scene(cv):
    w, h, X, Y = cv.w, cv.h, cv.X, cv.Y
    s = min(w, h) / 108
    horizon = h * 0.62
    sun = (w * 0.62, h * 0.40)

    cv.sky([(0, "#1d2350"), (0.35, "#6a4a88"), (0.62, "#e88a7a"), (0.85, "#ffc98a"), (1, "#ffe8b8")], 0, horizon, SKY)
    cv.glow(*sun, 6 * s, 50 * s, "#fff2c8", 0.7)
    cv.glow(*sun, 2 * s, 8 * s, "#ffffff", 1.0)
    # thin clouds lit from below
    cl = fbm(X / (28 * s), Y / (5 * s), 4, 9)
    cv.paint(smoothstep(0.55, 0.7, cl) * (Y < horizon * 0.7), mix("#ff9a8a", "#ffd6a8", np.clip(Y / horizon, 0, 1)), a=0.6)

    # three ranges: far (hazy, warm), mid, near (dark, cool)
    cv.ridge(0.50, 0.22, "#c88a9a", "#e8a89a", f=2.2, seed=3, depth=30 * s, m=FAR)
    cv.ridge(0.56, 0.17, "#6a5a8a", "#9a7a9a", f=3.0, seed=7, depth=24 * s, m=MID)
    # snow on the mid range where it faces the sun
    mid = cv.mask == MID
    snow = mid & (fbm(X / (6 * s), Y / (3 * s), 3, 2) > 0.55) & (X > sun[0] - 30 * s)
    cv.paint(snow, "#ffe0d0", a=0.7)
    cv.ridge(0.615, 0.07, "#2a2a48", "#3a3a5a", f=4.0, seed=11, depth=10 * s, m=NEAR)
    cv.mist(horizon - 10 * s, horizon + 2 * s, "#f8d8d8", a=0.45, scale=20 * s)

    # pines along the near shore
    for i in range(int(w / (4 * s))):
        x = (i + 0.3 * np.sin(i * 7.1)) * 4 * s
        hh = (8 + 7 * abs(np.sin(i * 3.3))) * s * (1.4 if x < w * 0.25 or x > w * 0.8 else 0.8)
        cv.pine(x, horizon + 1, hh, "#141a2a", SHORE)

    # mirror lake with a little wobble, sun path, mist
    cv.reflect(horizon + 1, h, "#1a1e3a", amount=0.28, m=WATER, wobble=1.2 * s)
    path = np.exp(-(((X - sun[0]) / (5 * s + (Y - horizon) * 0.25)) ** 2)) * (Y > horizon)
    glint = smoothstep(0.55, 0.7, fbm(X / (3 * s), Y / (0.8 * s), 2, 5))
    cv.paint(path * glint, "#fff0c8", a=0.85, only=WATER)
    cv.mist(horizon, horizon + 14 * s, "#f0d0d8", a=0.35, scale=26 * s, seed=8)
    return {"n": 52, "balance": 0.25}
