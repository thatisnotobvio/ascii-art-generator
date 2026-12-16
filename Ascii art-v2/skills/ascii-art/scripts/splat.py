"""Gaussian splats -> a small RGB picture for the aart engine (CPU, numpy).

Reads 3D Gaussian Splatting files:
  .ply   (the standard 3DGS export: x y z, f_dc_0-2, opacity, scale_0-2, rot_0-3;
          plain point clouds with red/green/blue also work)
  .splat (32 bytes per splat: position, scale, rgba, rotation)
and renders one view from an orbit camera. The output is small (a few hundred
pixels), because the ASCII grid is small, so a CPU renderer is fast enough.
"""
import math

import numpy as np

C0 = 0.28209479177387814  # SH band-0 constant
PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
             "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
             "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8"}


def load(path, max_splats=1_500_000, seed=0):
    g = _load_splat(path) if path.lower().endswith(".splat") else _load_ply(path)
    n = len(g["pos"])
    if n > max_splats:  # keep the most opaque, then a random share of the rest
        keep = np.random.default_rng(seed).choice(n, max_splats, replace=False)
        g = {k: v[keep] for k, v in g.items()}
    return g


def _load_ply(path):
    data = open(path, "rb").read()
    end = data.index(b"end_header") + len(b"end_header")
    end += 2 if data[end:end + 2] == b"\r\n" else 1
    header = data[:end].decode("latin-1").splitlines()
    fmt, n, props, in_vertex = None, 0, [], False
    for line in header:
        p = line.split()
        if not p:
            continue
        if p[0] == "format":
            fmt = p[1]
        elif p[0] == "element":
            in_vertex = p[1] == "vertex"
            if in_vertex:
                n = int(p[2])
        elif p[0] == "property" and in_vertex:
            if p[1] == "list":
                raise ValueError("list properties in vertex element are not supported")
            props.append((p[2], PLY_TYPES[p[1]]))
    if fmt != "binary_little_endian":
        raise ValueError(f"only binary_little_endian PLY is supported (got {fmt})")
    dt = np.dtype([(name, "<" + t) for name, t in props])
    v = np.frombuffer(data, dt, count=n, offset=end)
    names = v.dtype.names
    pos = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    if "f_dc_0" in names:
        col = np.clip(0.5 + C0 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1), 0, 1) * 255
    elif "red" in names:
        col = np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.float32)
    else:
        col = np.full((n, 3), 200, np.float32)
    alpha = 1 / (1 + np.exp(-v["opacity"].astype(np.float32))) if "opacity" in names else np.full(n, 0.9, np.float32)
    if "scale_0" in names:
        scale = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1).astype(np.float32))
    else:  # point cloud: size from typical spacing
        ext = np.percentile(pos, 95, 0) - np.percentile(pos, 5, 0)
        scale = np.full((n, 3), float(np.linalg.norm(ext)) / max(50.0, n ** (1 / 3)) * 0.6, np.float32)
    if "rot_0" in names:
        rot = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1).astype(np.float32)
    else:
        rot = np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1))
    return {"pos": pos, "col": col.astype(np.float32), "alpha": alpha.astype(np.float32), "scale": scale, "rot": rot}


def _load_splat(path):
    raw = np.fromfile(path, np.uint8)
    n = len(raw) // 32
    raw = raw[: n * 32].reshape(n, 32)
    f = raw[:, :24].copy().view(np.float32).reshape(n, 6)
    rgba = raw[:, 24:28].astype(np.float32)
    rot = (raw[:, 28:32].astype(np.float32) - 128) / 128
    return {"pos": f[:, :3], "scale": f[:, 3:6], "col": rgba[:, :3], "alpha": rgba[:, 3] / 255, "rot": rot}


def _quat_to_mat(q):
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


UPS = {"y": [0, 1, 0], "-y": [0, -1, 0], "z": [0, 0, 1], "-z": [0, 0, -1], "x": [1, 0, 0], "-x": [-1, 0, 0]}


def render(g, w, h, yaw=0.0, pitch=15.0, dist=None, fov=50.0, up="-y", target=None, bg=(9, 9, 11),
           slices=48, rmax=14):
    """Render one view. yaw/pitch in degrees orbit the scene centre; dist is a multiple of
    the scene radius (default 2.8); up is the scene's up axis (3DGS/COLMAP scans are usually -y)."""
    pos, col, alpha, scale, rot = g["pos"], g["col"], g["alpha"], g["scale"], g["rot"]
    solid = alpha > 0.3
    ctr = np.median(pos[solid] if solid.sum() > 100 else pos, 0) if target is None else np.asarray(target, np.float32)
    rad = float(np.percentile(np.linalg.norm(pos[solid] - ctr, axis=1), 75)) if solid.sum() > 100 else 1.0
    dist = (2.8 if dist is None else dist) * rad
    u = np.array(UPS[up], np.float32)
    ref = np.array([0, 0, 1], np.float32) if abs(u[2]) < 0.9 else np.array([1, 0, 0], np.float32)
    f0 = ref - u * np.dot(ref, u)
    f0 /= np.linalg.norm(f0)
    s0 = np.cross(u, f0)
    ya, pa = math.radians(yaw), math.radians(pitch)
    fh = math.cos(ya) * f0 + math.sin(ya) * s0                 # horizontal look direction
    fwd = math.cos(pa) * fh - math.sin(pa) * u                 # looking slightly down when pitch > 0
    eye = ctr - fwd * dist
    right = np.cross(fwd, u)
    right /= np.linalg.norm(right)
    cup = np.cross(right, fwd)
    V = np.stack([right, -cup, fwd]).astype(np.float32)       # world -> camera (x right, y down, z forward)

    pc = (pos - eye) @ V.T
    z = pc[:, 2]
    ok = z > dist * 0.05
    pc, z, col, alpha, scale, rot = pc[ok], z[ok], col[ok], alpha[ok], scale[ok], rot[ok]
    fy = 0.5 * h / math.tan(math.radians(fov) / 2)
    fx = fy
    uu = fx * pc[:, 0] / z + w / 2
    vv = fy * pc[:, 1] / z + h / 2
    # 3D covariance -> camera -> screen (EWA)
    M = _quat_to_mat(rot) * scale[:, None, :]
    S = M @ M.transpose(0, 2, 1)
    Sc = V[None] @ S @ V.T[None]
    J = np.zeros((len(z), 2, 3), np.float32)
    J[:, 0, 0] = fx / z
    J[:, 0, 2] = -fx * pc[:, 0] / (z * z)
    J[:, 1, 1] = fy / z
    J[:, 1, 2] = -fy * pc[:, 1] / (z * z)
    S2 = J @ Sc @ J.transpose(0, 2, 1)
    a, b, c = S2[:, 0, 0] + 0.3, S2[:, 0, 1], S2[:, 1, 1] + 0.3
    det = a * c - b * b
    good = det > 1e-8
    inv = np.stack([c, -b, a], 1) / np.where(good, det, 1)[:, None]
    lam = 0.5 * (a + c) + np.sqrt(np.maximum(0.25 * (a - c) ** 2 + b * b, 0))
    r = np.minimum(np.ceil(3 * np.sqrt(lam)), rmax).astype(int)
    vis = good & (uu + r >= 0) & (uu - r < w) & (vv + r >= 0) & (vv - r < h) & (alpha > 1 / 255)
    uu, vv, z, col, alpha, inv, r = uu[vis], vv[vis], z[vis], col[vis], alpha[vis], inv[vis], r[vis]

    out = np.broadcast_to(np.asarray(bg, np.float32), (h * w, 3)).copy()
    if len(z) == 0:
        return out.reshape(h, w, 3)
    order = np.argsort(-z)                                     # back to front
    bounds = np.linspace(0, len(order), slices + 1).astype(int)
    for s in range(slices):
        ids = order[bounds[s]:bounds[s + 1]]
        if len(ids) == 0:
            continue
        sca, sa, sl = np.zeros((h * w, 3)), np.zeros(h * w), np.zeros(h * w)
        for rr in np.unique(r[ids]):
            k = ids[r[ids] == rr]
            d = np.arange(-rr, rr + 1)
            dy, dx = np.meshgrid(d, d, indexing="ij")
            dx, dy = dx.ravel(), dy.ravel()
            px = np.floor(uu[k])[:, None].astype(int) + dx[None]
            py = np.floor(vv[k])[:, None].astype(int) + dy[None]
            ex, ey = px + 0.5 - uu[k][:, None], py + 0.5 - vv[k][:, None]
            pw = -0.5 * (inv[k, 0:1] * ex * ex + 2 * inv[k, 1:2] * ex * ey + inv[k, 2:3] * ey * ey)
            al = np.minimum(0.99, alpha[k][:, None] * np.exp(np.minimum(pw, 0)))
            m = (al > 1 / 255) & (px >= 0) & (px < w) & (py >= 0) & (py < h)
            idx = (py * w + px)[m]
            am = al[m]
            cm = np.broadcast_to(col[k][:, None, :], (len(k), len(dx), 3))[m]
            sa += np.bincount(idx, am, h * w)
            sl += np.bincount(idx, np.log1p(-am), h * w)
            for ch in range(3):
                sca[:, ch] += np.bincount(idx, am * cm[:, ch], h * w)
        A = 1 - np.exp(sl)
        Cs = sca / np.maximum(sa, 1e-6)[:, None]
        out = Cs * A[:, None] + out * (1 - A[:, None])
    return np.clip(out, 0, 255).reshape(h, w, 3).astype(np.float32)
