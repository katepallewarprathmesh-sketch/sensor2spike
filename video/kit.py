"""Shared drawing primitives for the Sensor2Spike promo video."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1920, 1080
FPS = 30

# ------------------------------------------------------------------ palette
BG_DEEP = (7, 10, 20)
BG_MID = (12, 17, 32)
CYAN = (34, 211, 238)
CYAN_DIM = (14, 116, 144)
AMBER = (251, 191, 36)
VIOLET = (167, 139, 250)
EMERALD = (52, 211, 153)
ROSE = (251, 113, 133)
WHITE = (248, 250, 252)
MUTED = (148, 163, 184)
DIM = (60, 72, 92)
CARD = (17, 23, 41)

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = ("bold" if bold else "regular", size)
    if key not in _FONT_CACHE:
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        _FONT_CACHE[key] = ImageFont.truetype(str(FONT_DIR / name), size)
    return _FONT_CACHE[key]


# ------------------------------------------------------------------ easing
def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def ease_out(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t: float) -> float:
    t = clamp(t)
    return t * t * (3.0 - 2.0 * t)


def ease_out_back(t: float) -> float:
    t = clamp(t)
    c1, c3 = 1.70158, 2.70158
    return 1 + c3 * (t - 1) ** 3 + c1 * (t - 1) ** 2


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def mix(c1, c2, t: float):
    t = clamp(t)
    return tuple(int(round(c1[i] + (c2[i] - c1[i]) * t)) for i in range(3))


# ------------------------------------------------------------------ background
def make_background() -> Image.Image:
    """Dark vertical gradient with a soft centre bloom and film grain."""
    ys = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]

    top = np.array(BG_MID, dtype=np.float32)
    bottom = np.array(BG_DEEP, dtype=np.float32)
    base = top[None, None, :] * (1.0 - ys[..., None]) + bottom[None, None, :] * ys[..., None]
    base = np.repeat(base, W, axis=1)

    # Radial bloom anchored just above centre.
    cx, cy, radius = 0.5, 0.32, 0.62
    dist = np.sqrt(((xs - cx) * 1.0) ** 2 + ((ys - cy) * 0.75) ** 2)
    bloom = np.clip(1.0 - dist / radius, 0.0, 1.0) ** 2.2
    base += bloom[..., None] * np.array([10, 26, 42], dtype=np.float32)

    # Vignette.
    vdist = np.sqrt(((xs - 0.5) * 1.25) ** 2 + ((ys - 0.5) * 1.05) ** 2)
    vignette = np.clip((vdist - 0.35) / 0.75, 0.0, 1.0)[..., None]
    base *= 1.0 - 0.55 * vignette

    # Grain keeps flat gradients from banding after compression.
    rng = np.random.default_rng(11)
    base += rng.normal(0.0, 1.6, (H, W, 1)).astype(np.float32)

    arr = np.clip(base, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def make_glow(radius: int, color, strength: float = 1.0) -> Image.Image:
    """Pre-rendered radial glow sprite, pasted with alpha at varying positions."""
    size = radius * 2
    y, x = np.ogrid[-radius:radius, -radius:radius]
    dist = np.sqrt(x * x + y * y) / radius
    alpha = np.clip(1.0 - dist, 0.0, 1.0) ** 2.4 * 255.0 * strength
    sprite = np.zeros((size, size, 4), dtype=np.uint8)
    sprite[..., 0] = color[0]
    sprite[..., 1] = color[1]
    sprite[..., 2] = color[2]
    sprite[..., 3] = alpha.astype(np.uint8)
    return Image.fromarray(sprite, "RGBA")


# ------------------------------------------------------------------ text
def text_width(draw: ImageDraw.ImageDraw, s: str, f: ImageFont.FreeTypeFont) -> int:
    box = draw.textbbox((0, 0), s, font=f)
    return box[2] - box[0]


def text_height(draw: ImageDraw.ImageDraw, s: str, f: ImageFont.FreeTypeFont) -> int:
    box = draw.textbbox((0, 0), s, font=f)
    return box[3] - box[1]


def fit_font(
    draw: ImageDraw.ImageDraw,
    s: str,
    max_width: int,
    start: int,
    bold: bool = True,
    minimum: int = 18,
) -> ImageFont.FreeTypeFont:
    """Largest font size that keeps `s` inside max_width."""
    size = start
    while size > minimum and text_width(draw, s, font(size, bold)) > max_width:
        size -= 2
    return font(size, bold)


def draw_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    s: str,
    f: ImageFont.FreeTypeFont,
    fill=WHITE,
    anchor: str = "la",
    alpha: float = 1.0,
) -> None:
    if alpha <= 0.01:
        return
    if alpha >= 0.99:
        draw.text(xy, s, font=f, fill=fill, anchor=anchor)
    else:
        draw.text(xy, s, font=f, fill=(*fill, int(255 * clamp(alpha))), anchor=anchor)


def tracked_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    s: str,
    f: ImageFont.FreeTypeFont,
    fill=WHITE,
    tracking: float = 2.0,
    alpha: float = 1.0,
) -> float:
    """Letter-spaced text; returns the total width drawn."""
    x, y = xy
    total = sum(text_width(draw, ch, f) for ch in s) + tracking * max(len(s) - 1, 0)
    for ch in s:
        draw_text(draw, (x, y), ch, f, fill=fill, alpha=alpha)
        x += text_width(draw, ch, f) + tracking
    return total


# ------------------------------------------------------------------ shapes
def rounded_card(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    radius: int = 24,
    fill=CARD,
    outline=DIM,
    alpha: float = 1.0,
    glow=None,
) -> None:
    """Card with optional soft outer glow."""
    x0, y0, x1, y1 = (int(v) for v in box)
    if alpha <= 0.01:
        return
    if glow:
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        ld.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=(*glow, int(46 * alpha)))
        layer = layer.filter(ImageFilter.GaussianBlur(28))
        img.paste(layer, (0, 0), layer)

    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    ld.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=radius,
        fill=(*fill, int(235 * alpha)),
        outline=(*outline, int(190 * alpha)),
        width=2,
    )
    img.paste(layer, (0, 0), layer)


def progress_bar(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    t: float,
    color=CYAN,
    track=DIM,
    radius: int | None = None,
) -> None:
    x0, y0, x1, y1 = box
    r = radius if radius is not None else int((y1 - y0) / 2)
    draw.rounded_rectangle((x0, y0, x1, y1), radius=r, fill=track)
    w = (x1 - x0) * clamp(t)
    if w > 2:
        draw.rounded_rectangle((x0, y0, x0 + w, y1), radius=r, fill=color)


def dot_grid(img: Image.Image, spacing: int = 64, alpha: int = 16) -> None:
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for x in range(spacing // 2, W, spacing):
        for y in range(spacing // 2, H, spacing):
            d.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(*MUTED, alpha))
    img.paste(layer, (0, 0), layer)


# ------------------------------------------------------------------ raster
def spike_raster(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    seed: int,
    reveal: float = 1.0,
    rows: int = 26,
    cols: int = 130,
    density: float = 0.16,
    color=CYAN,
    dim_color=None,
    highlight_cols: tuple[int, int] | None = None,
) -> None:
    """Draw a neuron-by-time raster; spikes pop in as `reveal` grows."""
    x0, y0, x1, y1 = box
    rng = np.random.default_rng(seed)
    cw = (x1 - x0) / cols
    rh = (y1 - y0) / rows
    dots = math.sqrt(max(cw, 1.0) * max(rh, 1.0)) * 0.52

    for r in range(rows):
        # Some neurons are busier than others -- looks less synthetic.
        row_density = density * float(rng.uniform(0.25, 1.9))
        active = rng.random(cols) < row_density
        cy = y0 + rh * (r + 0.5)
        for c in np.flatnonzero(active):
            appear = clamp(reveal * 1.35 - (c / cols) * 0.35)
            if appear <= 0.05:
                continue
            alpha = clamp(appear * 1.6)
            col = color
            if highlight_cols and highlight_cols[0] <= c <= highlight_cols[1]:
                col = AMBER
            if dim_color is not None and appear < 0.35:
                col = dim_color
            d = dots * lerp(0.6, 1.0, appear)
            cx = x0 + cw * (c + 0.5)
            draw.ellipse((cx - d, cy - d, cx + d, cy + d), fill=col)


def waveform(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    seed: int,
    color=CYAN,
    width: int = 3,
    points: int = 520,
    phase: float = 0.0,
    amplitude: float = 1.0,
) -> None:
    """A smooth, sensor-like signal: a few dominant tones plus light noise."""
    x0, y0, x1, y1 = box
    rng = np.random.default_rng(seed)
    mid = (y0 + y1) / 2
    span = (y1 - y0) / 2

    # Sum of a handful of harmonics with decaying amplitude -> organic, not jagged.
    freqs = rng.uniform(0.6, 3.4, 5)
    amps = np.array([1.0, 0.62, 0.4, 0.24, 0.14]) * rng.choice([-1, 1], 5)
    phases = rng.uniform(0, 2 * math.pi, 5)

    xs = np.linspace(0.0, 1.0, points)
    signal = np.zeros(points)
    for f, a, ph in zip(freqs, amps, phases):
        signal += a * np.sin(2 * math.pi * f * xs + ph + phase * 2 * math.pi)
    # Light smooth ripple: noise low-pass filtered by convolution.
    noise = rng.normal(0, 1, points)
    kernel = np.exp(-0.5 * (np.linspace(-3, 3, 13)) ** 2)
    kernel /= kernel.sum()
    signal += 0.16 * np.convolve(noise, kernel, mode="same")

    signal /= max(np.abs(signal).max(), 1e-9)
    ys = mid - signal * span * 0.84 * amplitude
    pts = [(x0 + (x1 - x0) * xs[i], ys[i]) for i in range(points)]
    draw.line(pts, fill=color, width=width, joint="curve")
