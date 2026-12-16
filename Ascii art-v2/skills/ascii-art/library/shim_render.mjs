// Render one frame of an ascii-magic-art piece through its own runtime/canvas.js,
// using a tiny software canvas. Pixels (fills, dots) are rasterised here; glyphs are
// written to a JSON list for Python/PIL to draw on top (Node has no font rasteriser).
// usage: node shim_render.mjs <repo> <pieceFile> <t> <look|original> <W> <H> <fit> <bg> <out_prefix>
import fs from "node:fs";
const [, , REPO, PIECE, T = "2", LOOK = "original", WS = "1080", HS = "1920", FIT = "cover", BG = "#09090b", OUT = "out"] = process.argv;

class ImageDataShim { constructor(w, h) { this.width = w; this.height = h; this.data = new Uint8ClampedArray(w * h * 4); } }
globalThis.ImageData = ImageDataShim;

class Path2DShim {
  constructor() { this.shapes = []; }
  moveTo() {}
  arc(cx, cy, r) { this.shapes.push(["c", cx, cy, r]); }
  rect(x, y, w, h) { this.shapes.push(["r", x, y, w, h]); }
}
globalThis.Path2D = Path2DShim;

const hexRGB = (s) => {
  if (!s) return [228, 228, 231];
  if (s.startsWith("rgb")) return s.match(/[\d.]+/g).slice(0, 3).map(Number);
  s = s.replace("#", "");
  if (s.length === 3) s = s.split("").map((c) => c + c).join("");
  return [0, 2, 4].map((i) => parseInt(s.slice(i, i + 2), 16));
};

function makeCanvas() {
  const cv = { width: 0, height: 0, buf: null, texts: [] };
  const ensure = () => { if (!cv.buf || cv.buf.width !== cv.width || cv.buf.height !== cv.height) cv.buf = new ImageDataShim(cv.width, cv.height); };
  const blend = (x, y, rgb, a) => {
    if (x < 0 || y < 0 || x >= cv.width || y >= cv.height || a <= 0) return;
    const d = cv.buf.data, o = (y * cv.width + x) * 4, A = d[o + 3] / 255, na = a + A * (1 - a);
    for (let k = 0; k < 3; k++) d[o + k] = (rgb[k] * a + d[o + k] * A * (1 - a)) / na;
    d[o + 3] = na * 255;
  };
  const ctx = {
    canvas: cv, fillStyle: "#000", font: "12px mono", textBaseline: "middle", globalAlpha: 1,
    save() {}, restore() {}, beginPath() {}, clip() {}, setTransform() {}, clearRect() {},
    fillRect(x, y, w, h) {
      ensure(); const rgb = hexRGB(this.fillStyle), a = this.globalAlpha;
      const x0 = Math.max(0, Math.floor(x)), x1 = Math.min(cv.width, Math.ceil(x + w)), y0 = Math.max(0, Math.floor(y)), y1 = Math.min(cv.height, Math.ceil(y + h));
      for (let yy = y0; yy < y1; yy++) for (let xx = x0; xx < x1; xx++) {
        const cov = (Math.min(xx + 1, x + w) - Math.max(xx, x)) * (Math.min(yy + 1, y + h) - Math.max(yy, y));
        blend(xx, yy, rgb, a * Math.max(0, Math.min(1, cov)));
      }
    },
    fill(p) {
      ensure(); const rgb = hexRGB(this.fillStyle), a = this.globalAlpha;
      for (const s of p.shapes) {
        if (s[0] === "r") { this.fillRect(s[1], s[2], s[3], s[4]); continue; }
        const [, cx, cy, r] = s;
        for (let yy = Math.floor(cy - r - 1); yy <= Math.ceil(cy + r + 1); yy++) for (let xx = Math.floor(cx - r - 1); xx <= Math.ceil(cx + r + 1); xx++) {
          let c = 0;
          for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) { const dx = xx + (i + 0.5) / 4 - cx, dy = yy + (j + 0.5) / 4 - cy; if (dx * dx + dy * dy <= r * r) c++; }
          if (c) blend(xx, yy, rgb, a * c / 16);
        }
      }
    },
    fillText(g, x, y) {
      const px = parseFloat(this.font);
      cv.texts.push([g, x, y, px, this.fillStyle]);
    },
    getImageData(x, y, w, h) { ensure(); const im = new ImageDataShim(w, h); im.data.set(cv.buf.data); return im; },
    putImageData(img) { ensure(); cv.buf.data.set(img.data); },
    drawImage() {},
  };
  cv.getContext = () => ctx;
  return cv;
}

const mod = await import(PIECE);
const { renderTo } = await import(`${REPO}/runtime/canvas.js`);
const draw = mod.default();
let frame = draw(parseFloat(T));
for (let k = 0; k < 2 && frame && typeof frame.then === "function"; k++) frame = await frame;
const cv = makeCanvas();
renderTo(cv, frame, mod.meta.palette, {
  width: parseInt(WS), height: parseInt(HS), fit: FIT, bg: BG, meta: mod.meta,
  look: LOOK === "original" ? {} : { look: LOOK },
});
fs.writeFileSync(`${OUT}.rgba`, Buffer.from(cv.buf.data.buffer));
fs.writeFileSync(`${OUT}.json`, JSON.stringify({ w: cv.width, h: cv.height, texts: cv.texts, meta: { slug: mod.meta.slug, cols: mod.meta.cols, rows: mod.meta.rows } }));
