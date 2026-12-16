---
name: "ascii-art"
description: Make still ASCII / halftone art (PNG) from a text prompt, an image, or a 3D Gaussian splat (.ply/.splat), with the bundled aart engine; optional add-on library of 732 ready-made pieces (ascii-magic-art, MIT). Use when the user asks for ASCII art, dot, braille or halftone art, or character art from a 3D scan.
---

# ASCII art (still PNG)

The aart engine (`scripts/aart.py`) works in four steps: paint a small picture, balance its tones, fit a palette, then draw every cell in a look. Rendering is pure Python and needs no tokens. Keep your token cost low: don't paste code into chat, don't read `aart.py` or `splat.py`, and look at the result once, at half size.

`SKILL_DIR` means this skill's base directory. You need python3 with numpy, pillow and scipy. Node 18+ is needed only for the library add-on.

## 1. Ask (one card, skip anything already answered)

1. **Source**: Describe it (default) · Upload an image · Gaussian splat file (.ply / .splat)
2. **Size**: 9:16 Reels/Stories (default) · 1:1 Square · 4:5 Feed post · 16:9 Wide
3. **Look**: ASCII characters (default) · Halftone dots · Braille · Dither. These are also accepted via Other: dense, blocks, numbers, binary, letters, lines, squares.

Then ask for the prompt or the file if it's missing.

## 2. Build, by source

- **Image**: `--image <path>`. No code. If the image is a screenshot, crop out the app UI with PIL first.
- **Gaussian splat**: `--splat <file>`. It renders one view on the CPU in seconds, then draws it as ASCII.
  - The camera is set with `--cam yaw,pitch,distance,fov`. The default `30,18,2.8,50` orbits 30°, looks 18° down, sits at 2.8× the scene radius and uses a 50° field of view.
  - Most phone and 3DGS scans have `-y` as up, which is the default. If the scene renders upside down, use `--up y`. Use `--up z` for some exporters.
  - Look at the preview. If the subject is off-frame, adjust yaw, pitch or distance once.
  - Splats can't be made from photos here, because that needs GPU training. Users export a splat from apps like Polycam, Luma or Scaniverse.
- **Prompt**, in this order (cheapest first):
  1. **Presets**: `render.py --list-presets`. If one fits (for example neon_street or mountain_lake), use `--preset <name>`. Presets adapt to every aspect.
  2. **Library add-on**: `python3 SKILL_DIR/library/search.py "<prompt words>"`. If a piece fits well (score ≥ 8 and its note matches), use `--piece <slug>`. The pieces are landscape, so they're best at 16:9 or 1:1; braille falls back to dots. Credit the pieces to the ascii-magic-art library (MIT).
  3. **Write a scene**: follow `SKILL_DIR/references/writing-scenes.md`. Write `scene_<slug>.py` in the working directory, then use `--scene`. A strong scene is worth saving as a new preset if the user asks.

## 3. Render

```
python3 SKILL_DIR/scripts/render.py --preset|--scene|--image|--splat|--piece <src> \
  --look ascii --aspect 9:16 --out <name>.png --preview <name>_prev.png
```
- Optional flags: `--detail coarse|normal|fine` (grid density), `--contrast 0..1`, `--bg "#hex"`.
- Read `_prev.png` once. For a written scene, allow at most one fix pass, and only for clear problems: a missing subject, a muddy or too-dark picture, or a broken shape.

## 4. Deliver

Send the PNG with SendUserFile, plus one line about it. Offer one cheap follow-up. Another look, size or camera angle is just a re-render.
