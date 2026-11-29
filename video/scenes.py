"""Scene renderers for the Sensor2Spike product film.

Each scene draws a full 1920x1080 frame given (image, draw, progress, local_time).
Content fades in and out against a constant background so cuts are seamless.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from kit import (
    AMBER, BG_DEEP, CARD, CYAN, CYAN_DIM, DIM, EMERALD, H, MUTED, ROSE, VIOLET, W, WHITE,
    clamp, dot_grid, draw_text, ease_in_out, ease_out, ease_out_back, fit_font, font, lerp,
    mix, progress_bar, rounded_card, spike_raster, text_width, tracked_text, waveform,
)


# ------------------------------------------------------------------ helpers
def centre(d: ImageDraw.ImageDraw, y: float, s: str, f, fill=WHITE, alpha=1.0):
    w = text_width(d, s, f)
    draw_text(d, (W / 2 - w / 2, y), s, f, fill=fill, alpha=alpha)
    return w


def centre_tracked(d: ImageDraw.ImageDraw, y: float, s: str, f, fill=CYAN, tracking=10, alpha=1.0):
    w = sum(text_width(d, c, f) for c in s) + tracking * max(len(s) - 1, 0)
    tracked_text(d, (W / 2 - w / 2, y), s, f, fill=fill, tracking=tracking, alpha=alpha)
    return w


def window_alpha(t: float, dur: float, fin: float = 0.45, fout: float = 0.38) -> float:
    """Fade content in at the head and out at the tail of a scene."""
    return min(clamp(t / fin), clamp((dur - t) / fout))


def hairline(d: ImageDraw.ImageDraw, x0, x1, y, color=DIM, alpha=1.0):
    d.line([(x0, y), (x1, y)], fill=(*color, int(255 * clamp(alpha))), width=2)


def badge(d: ImageDraw.ImageDraw, x, y, label: str, color, alpha=1.0, size=24):
    f = font(size, True)
    pad_x, pad_y = 20, 12
    w = text_width(d, label, f) + pad_x * 2
    h = size + pad_y * 2
    d.rounded_rectangle((x, y, x + w, y + h), radius=int(h / 2),
                        fill=(*color, int(38 * alpha)), outline=(*color, int(150 * alpha)), width=2)
    d.text((x + pad_x, y + pad_y - 2), label, font=f, fill=(*color, int(255 * alpha)))
    return w


def arrow_chevron(d: ImageDraw.ImageDraw, x, y, size, color=CYAN, alpha=1.0):
    d.line([(x, y - size), (x + size * 0.8, y), (x, y + size)],
           fill=(*color, int(255 * alpha)), width=4, joint="curve")


# ================================================================== S1 title
def s1_title(img, d, p, t, dur):
    a = window_alpha(t, dur, 0.7, 0.5)

    # Slow breathing glow behind the wordmark.
    glow_r = 420
    pulse = 0.34 + 0.06 * math.sin(t * 1.5)
    gy = int(430 - glow_r)
    img.paste(_glow_cache("cyan_big", glow_r, CYAN), (int(W / 2 - glow_r), gy),
              _mask("cyan_big", glow_r, CYAN, pulse * a))

    spike_raster(d, (140, 760, W - 140, 1010), seed=31, reveal=clamp(t / 2.6),
                 rows=20, cols=150, density=0.11, color=(22, 96, 116))

    centre_tracked(d, 300, "SENSOR2SPIKE", font(26, True), fill=CYAN, tracking=13,
                   alpha=a * clamp(t / 0.9))

    # Wordmark rises slightly as it appears.
    rise = (1 - ease_out(clamp(t / 1.1))) * 26
    f_big = font(150, True)
    w = text_width(d, "Sensor2Spike", f_big)
    d.text((W / 2 - w / 2, 352 + rise), "Sensor2Spike", font=f_big,
           fill=(*WHITE, int(255 * a * clamp(t / 1.1))))

    sub = "From raw sensor streams to spike trains."
    f_sub = font(46)
    ws = text_width(d, sub, f_sub)
    draw_text(d, (W / 2 - ws / 2, 560), sub, f_sub, fill=MUTED,
              alpha=a * clamp((t - 0.7) / 0.9))

    if t > 1.5:
        ba = a * clamp((t - 1.5) / 0.8)
        badges = ["5 encoders", "Trained SNN", "Reproducible", "MIT"]
        widths = [text_width(d, b, font(24, True)) + 40 for b in badges]
        gap = 18
        total = sum(widths) + gap * (len(badges) - 1)
        x = W / 2 - total / 2
        for label, bw in zip(badges, widths):
            badge(d, x, 640, label, CYAN, alpha=ba * 0.85)
            x += bw + gap


# ================================================================== S2 problem
def s2_problem(img, d, p, t, dur):
    a = window_alpha(t, dur)

    centre(d, 92, "Two languages, one sensor", fit_font(d, "Two languages, one sensor", 1400, 66), fill=WHITE, alpha=a)
    centre(d, 182, "Your sensor speaks continuous time. Neuromorphic hardware speaks events.",
           font(32), fill=MUTED, alpha=a * clamp((t - 0.5) / 0.9))

    # Left panel: continuous waveform.
    la = a * clamp(t / 1.2)
    rounded_card(img, d, (110, 280, 900, 720), radius=26, alpha=la, outline=CYAN_DIM)
    draw_text(d, (150, 312), "RAW SIGNAL", font(22, True), fill=CYAN, alpha=la)
    draw_text(d, (150, 348), "continuous, clock-driven", font(24), fill=MUTED, alpha=la)
    waveform(d, (150, 420, 860, 660), seed=5, color=CYAN, width=4,
             phase=t * 0.06, amplitude=1.0)
    draw_text(d, (150, 676), "every sample costs energy to move", font(24), fill=MUTED, alpha=la)

    # Right panel: discrete event raster.
    ra = a * clamp((t - 0.8) / 1.2)
    rounded_card(img, d, (1020, 280, 1810, 720), radius=26, alpha=ra, outline=AMBER)
    draw_text(d, (1060, 312), "SPIKES", font(22, True), fill=AMBER, alpha=ra)
    draw_text(d, (1060, 348), "events in time, sparse", font(24), fill=MUTED, alpha=ra)
    spike_raster(d, (1060, 430, 1770, 640), seed=9, reveal=clamp((t - 1.0) / 1.8),
                 rows=14, cols=76, density=0.085, color=AMBER)
    draw_text(d, (1060, 676), "energy spent only when something happens", font(24), fill=MUTED, alpha=ra)

    # Divider arrow between the panels.
    m = a * clamp((t - 1.6) / 0.9)
    d.ellipse((930, 476, 990, 536), fill=(*CARD, 255), outline=(*DIM, 200), width=2)
    arrow_chevron(d, 950, 506, 13, color=CYAN, alpha=m)

    # Bottom statement.
    sa = a * clamp((t - 2.2) / 1.0)
    hairline(d, 110, 1810, 792, alpha=sa * 0.7)
    centre(d, 836, "Nothing in a standard ML stack speaks this language.",
           font(40, True), fill=WHITE, alpha=sa)
    centre(d, 900, "So teams bridge it by hand, every time.", font(30), fill=MUTED, alpha=sa)


# ================================================================== S3 gap
def s3_gap(img, d, p, t, dur):
    a = window_alpha(t, dur)

    centre(d, 110, "The work nobody budgets for", fit_font(d, "The work nobody budgets for", 1400, 62),
           fill=WHITE, alpha=a)

    chores = [
        "Write the spike encoder",
        "Write the evaluation harness",
        "Tune parameters by hand",
        "Remember which run gave the best number",
    ]
    rows = []
    for i, c in enumerate(chores):
        appear = a * clamp((t - 0.5 - i * 0.55) / 0.55)
        y = 300 + i * 92
        # Strike-through sinks in after the row lands.
        strike = clamp((t - 1.4 - i * 0.55) / 0.6)

        x = 300
        d.rounded_rectangle((x - 46, y + 4, x - 2, y + 48), radius=8,
                            fill=(*ROSE, 30), outline=(*ROSE, 170), width=2)
        if strike > 0.05:
            d.line([(x - 34, y + 16), (x - 22, y + 30), (x - 10, y + 12)],
                   fill=(*ROSE, int(255 * strike)), width=4, joint="curve")
        draw_text(d, (x + 10, y), c, font(40), fill=mix(MUTED, DIM, strike), alpha=appear)

        if strike > 0:
            tw = text_width(d, c, font(40))
            d.line([(x + 10, y + 30), (x + 10 + tw * ease_out(strike), y + 30)],
                   fill=(*DIM, int(230 * strike)), width=3)

    # Replacement line.
    ra = a * clamp((t - 4.2) / 1.0)
    hairline(d, 300, 1620, 700, alpha=ra * 0.8)
    d.ellipse((296, 812, 320, 836), fill=(*EMERALD, int(255 * ra)))
    draw_text(d, (350, 792), "One import, one pipeline, every result reproducible.",
              font(46, True), fill=EMERALD, alpha=ra)
    draw_text(d, (350, 866), "That is the entire gap Sensor2Spike closes.", font(30),
              fill=MUTED, alpha=ra)


# ================================================================== S4 pipeline
def s4_pipeline(img, d, p, t, dur):
    a = window_alpha(t, dur)

    centre(d, 100, "Raw signal in. Decision out.",
           fit_font(d, "Raw signal in. Decision out.", 1400, 68), fill=WHITE, alpha=a)
    centre(d, 190, "One small, stable Python interface end to end.", font(32), fill=MUTED,
           alpha=a * clamp((t - 0.4) / 0.8))

    stages = [
        ("SIGNAL", "sensor stream", CYAN),
        ("ENCODER", "5 strategies", AMBER),
        ("SNN", "trained network", VIOLET),
        ("DECISION", "class + energy", EMERALD),
    ]
    bw, bh, gap = 340, 190, 105
    total = bw * 4 + gap * 3
    x0 = W / 2 - total / 2
    y0 = 380

    for i, (title, sub, color) in enumerate(stages):
        lit = clamp((t - 0.9 - i * 0.85) / 0.7)
        bx = x0 + i * (bw + gap)
        scale = lerp(0.94, 1.0, ease_out_back(lit)) if lit > 0 else 0.94
        w_, h_ = bw * scale, bh * scale
        cx, cy = bx + bw / 2, y0 + bh / 2
        box = (cx - w_ / 2, cy - h_ / 2, cx + w_ / 2, cy + h_ / 2)

        rounded_card(img, d, box, radius=24, alpha=a * (0.35 + 0.65 * lit),
                     outline=color if lit > 0.4 else DIM,
                     glow=color if lit > 0.5 else None)
        draw_text(d, (bx + 32, y0 + 30), title, font(26, True),
                  fill=color, alpha=a * (0.45 + 0.55 * lit))
        draw_text(d, (bx + 32, y0 + 74), sub, font(22), fill=MUTED,
                  alpha=a * (0.35 + 0.65 * lit))

        # Little glyph inside each card.
        gx, gy = bx + 32, y0 + 122
        if i == 0:
            waveform(d, (gx, gy - 4, gx + 250, gy + 44), seed=2, color=(*color,), width=2,
                     phase=t * 0.1)
        elif i == 1:
            for k in range(11):
                hgt = 6 + abs(math.sin(k * 1.7 + t * 2)) * 34
                d.rectangle((gx + k * 22, gy + 44 - hgt, gx + k * 22 + 12, gy + 44),
                            fill=(*color, int(200 * lit)))
        elif i == 2:
            for k in range(5):
                d.ellipse((gx + k * 54, gy + 8, gx + k * 54 + 26, gy + 34),
                          outline=(*color, int(200 * lit)), width=2)
                if k:
                    d.line([(gx + k * 54 - 28, gy + 21), (gx + k * 54, gy + 21)],
                           fill=(*color, int(140 * lit)), width=2)
        else:
            chev = clamp((t - 3.4) / 1.2)
            d.line([(gx + 10, gy + 44), (gx + 70, gy + 10), (gx + 130, gy + 44)],
                   fill=(*color, int(220 * chev)), width=4, joint="curve")

    # Connectors with travelling pulses.
    for i in range(3):
        cx0 = x0 + (i + 1) * bw + i * gap
        cy = y0 + bh / 2
        prog = clamp((t - 1.3 - i * 0.85) / 0.6)
        d.line([(cx0 + 6, cy), (cx0 + gap - 6, cy)], fill=(*DIM, int(200 * a)), width=2)
        d.line([(cx0 + 6, cy), (cx0 + 6 + (gap - 12) * prog, cy)],
               fill=(*CYAN, int(230 * a)), width=3)
        if prog > 0.95:
            for k in range(3):
                ph = (t * 0.55 + k / 3) % 1.0
                px = cx0 + 6 + (gap - 12) * ph
                d.ellipse((px - 4, cy - 4, px + 4, cy + 4), fill=(*CYAN, int(230 * a)))

    # Footnote stats.
    fa = a * clamp((t - 4.6) / 1.0)
    hairline(d, 300, 1620, 690, alpha=fa * 0.6)
    stats = [("52", "public names"), ("5", "encoders"), ("3", "SNN backends"), ("1", "contract")]
    for i, (big, label) in enumerate(stats):
        cx = W / 2 + (i - 1.5) * 330
        wb = text_width(d, big, font(72, True))
        d.text((cx - wb / 2, 730), big, font=font(72, True), fill=(*WHITE, int(255 * fa)))
        wl = text_width(d, label, font(26))
        d.text((cx - wl / 2, 818), label, font=font(26), fill=(*MUTED, int(255 * fa)))


# ================================================================== S5 encoders
def _encoder_glyph(d, box, kind, seed, reveal, color):
    """A small raster whose *texture* makes the encoding strategy obvious."""
    x0, y0, x1, y1 = box
    rows, cols = 12, 46
    rng = np.random.default_rng(seed)
    cw = (x1 - x0) / cols
    rh = (y1 - y0) / rows
    rad = min(cw, rh) * 0.40

    for r in range(rows):
        for c in range(cols):
            x = c / (cols - 1)          # 0..1 across the window
            if kind == "rate":
                # Density ramps with amplitude: sparse early, dense late.
                on = rng.random() < 0.06 + 0.62 * (x ** 1.5)
            elif kind == "latency":
                # Nearly everything lands in the first slice, then silence.
                on = (x < 0.14 and rng.random() < 0.62) or rng.random() < 0.012
            elif kind == "threshold":
                # Strictly periodic crossings -- evenly spaced vertical stripes.
                on = (c % 8 in (0, 1)) and rng.random() < 0.55
            elif kind == "delta":
                # Bursts wherever the signal changes slope, irregular gaps between.
                burst = (c // 3) % 5 == 0
                on = (burst and rng.random() < 0.40) or rng.random() < 0.006
            else:  # population -- every neuron active, values in the pattern
                on = rng.random() < 0.55 + 0.25 * math.sin(r * 0.9 + x * 5.0)
            if not on:
                continue
            appear = clamp(reveal * 1.6 - (c / cols) * 0.5)
            if appear <= 0.04:
                continue
            cx = x0 + cw * (c + 0.5)
            cy = y0 + rh * (r + 0.5)
            d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad),
                      fill=(*color, int(255 * clamp(appear))))


def s5_encoders(img, d, p, t, dur):
    a = window_alpha(t, dur)

    centre(d, 84, "Five ways to speak spike", fit_font(d, "Five ways to speak spike", 1400, 64),
           fill=WHITE, alpha=a)
    centre(d, 168, "Same signal. Five different representations. The choice changes everything downstream.",
           font(30), fill=MUTED, alpha=a * clamp((t - 0.4) / 0.8))

    encoders = [
        ("rate", "Rate", "density of firing", CYAN),
        ("latency", "Latency", "time to first spike", AMBER),
        ("threshold", "Threshold", "crossing events", VIOLET),
        ("delta", "Delta", "change, not level", EMERALD),
        ("population", "Population", "many neurons, one value", ROSE),
    ]

    cw, ch = 330, 620
    gap = 30
    total = cw * 5 + gap * 4
    x0 = W / 2 - total / 2
    y0 = 258

    for i, (kind, name, tagline, color) in enumerate(encoders):
        lit = clamp((t - 0.9 - i * 1.5) / 0.85)
        active = 0.42 + 0.58 * lit
        bx = x0 + i * (cw + gap)
        rounded_card(img, d, (bx, y0, bx + cw, y0 + ch), radius=22,
                     alpha=a * (0.5 + 0.5 * lit),
                     outline=color if lit > 0.45 else DIM,
                     glow=color if lit > 0.6 else None)

        _encoder_glyph(d, (bx + 26, y0 + 108, bx + cw - 26, y0 + 470), kind, 17 + i,
                       clamp((t - 0.9 - i * 1.5) / 1.3), color)

        draw_text(d, (bx + 26, y0 + 34), name, font(34, True), fill=color, alpha=a * active)
        f_tag = font(22)
        words = tagline.split()
        line, lines = "", []
        for wd in words:
            trial = (line + " " + wd).strip()
            if text_width(d, trial, f_tag) > cw - 52:
                lines.append(line)
                line = wd
            else:
                line = trial
        lines.append(line)
        for k, ln in enumerate(lines):
            draw_text(d, (bx + 26, y0 + 508 + k * 30), ln, f_tag, fill=MUTED, alpha=a * active)

        # Active underline.
        if lit > 0:
            d.rounded_rectangle((bx + 26, y0 + ch - 26, bx + 26 + (cw - 52) * ease_out(lit),
                                 y0 + ch - 20), radius=3, fill=(*color, int(220 * a)))


# ================================================================== S6 energy
def s6_energy(img, d, p, t, dur):
    a = window_alpha(t, dur)

    centre(d, 84, "Event count is the energy axis", fit_font(d, "Event count is the energy axis", 1400, 64),
           fill=WHITE, alpha=a)
    centre(d, 168, "One parameter — the encoder timestep — moves the whole power budget.",
           font(30), fill=MUTED, alpha=a * clamp((t - 0.4) / 0.8))

    data = [(0.5, 935), (1.0, 632), (2.0, 317), (5.0, 124)]
    maxv = 935

    left, right = 300, 1180
    top, bottom = 320, 780
    bar_h = 84
    slot = (bottom - top) / len(data)

    # Axis.
    d.line([(left, top - 10), (left, bottom + 10)], fill=(*DIM, int(220 * a)), width=2)
    for gi in range(0, 1001, 250):
        y = bottom - (gi / maxv) * (bottom - top)
        d.line([(left - 8, y), (right, y)], fill=(*DIM, int(60 * a)), width=1)

    for i, (dt, events) in enumerate(data):
        grow = ease_out_back(clamp((t - 0.8 - i * 0.75) / 1.1))
        y = top + slot * i + slot / 2
        color = mix(CYAN, EMERALD, i / (len(data) - 1))
        w = (right - left - 140) * (events / maxv) * grow

        draw_text(d, (left - 24, y - 16), f"{dt} ms", font(30, True), fill=MUTED,
                  anchor="ra", alpha=a)
        if w > 6:
            d.rounded_rectangle((left + 10, y - bar_h / 2, left + 10 + w, y + bar_h / 2),
                                radius=14, fill=(*color, int(235 * a)))
            d.rounded_rectangle((left + 10, y - bar_h / 2, left + 10 + w, y - bar_h / 2 + 12),
                                radius=14, fill=(*mix(color, WHITE, 0.18), int(120 * a)))
        val = int(events * clamp(grow))
        draw_text(d, (left + 26 + w, y - 20), f"{val:,}", font(38, True), fill=WHITE,
                  alpha=a * clamp(grow * 1.4))

    # Headline multiple.
    ha = a * clamp((t - 3.9) / 1.0)
    bx0 = 1260
    rounded_card(img, d, (bx0, 380, 1660, 620), radius=28, alpha=ha, outline=EMERALD, glow=EMERALD)
    mf = font(128, True)
    mw = text_width(d, "7.5x", mf)
    d.text((bx0 + 200 - mw / 2, 402), "7.5x", font=mf, fill=(*EMERALD, int(255 * ha)))
    centre_lbl = "fewer events"
    f_lbl = font(30, True)
    wl = text_width(d, centre_lbl, f_lbl)
    d.text((bx0 + 200 - wl / 2, 552), centre_lbl, font=f_lbl, fill=(*WHITE, int(255 * ha)))

    draw_text(d, (bx0 + 60, 656), "same task · same data · one parameter", font(24),
              fill=MUTED, alpha=ha)

    # Closing note.
    na = a * clamp((t - 5.0) / 1.0)
    centre(d, 856, "Fewer spikes in, proportionally less energy to compute.",
           font(38, True), fill=WHITE, alpha=na)


# ================================================================== S7 training
def s7_training(img, d, p, t, dur):
    a = window_alpha(t, dur)

    centre(d, 84, "Trained for real. Verified on every commit.",
           fit_font(d, "Trained for real. Verified on every commit.", 1500, 62), fill=WHITE, alpha=a)
    centre(d, 168, "Surrogate-gradient backpropagation through the unrolled recurrence.",
           font(30), fill=MUTED, alpha=a * clamp((t - 0.4) / 0.8))

    # Unrolled recurrence: neurons left to right.
    y_neuron = 400
    n = 6
    xs = [320 + i * 190 for i in range(n)]
    rad = 44

    for i, x in enumerate(xs):
        appear = a * clamp((t - 0.6 - i * 0.28) / 0.5)
        d.ellipse((x - rad, y_neuron - rad, x + rad, y_neuron + rad),
                  fill=(*CARD, int(255 * appear)),
                  outline=(*VIOLET, int(230 * appear)), width=3)
        # Spike badge inside.
        d.ellipse((x - 9, y_neuron - 9, x + 9, y_neuron + 9), fill=(*VIOLET, int(220 * appear)))
        if i:
            px = xs[i - 1]
            lit = clamp((t - 0.85 - i * 0.28) / 0.4)
            d.line([(px + rad + 4, y_neuron), (x - rad - 4, y_neuron)],
                   fill=(*DIM, int(200 * a)), width=2)
            if lit > 0:
                d.line([(px + rad + 4, y_neuron), (px + rad + 4 + (x - px - 2 * rad - 8) * lit, y_neuron)],
                       fill=(*AMBER, int(230 * a)), width=3)
                arrow_chevron(d, x - rad - 16, y_neuron, 8, color=AMBER, alpha=a * lit)

    draw_text(d, (xs[0], y_neuron + 62), "t = 1", font(24), fill=MUTED, anchor="ma", alpha=a)
    draw_text(d, (xs[-1], y_neuron + 62), f"t = {n}", font(24), fill=MUTED, anchor="ma", alpha=a)
    draw_text(d, (W / 2 - 130, y_neuron - 118), "forward pass", font(26, True), fill=AMBER, alpha=a)

    # Backward gradient arrows underneath.
    for i in range(n - 1, 0, -1):
        lit = clamp((t - 2.6 - (n - i) * 0.28) / 0.4)
        y = y_neuron + 132
        d.line([(xs[i] - rad - 4, y), (xs[i - 1] + rad + 4, y)],
               fill=(*DIM, int(140 * a)), width=2)
        if lit > 0:
            span = (xs[i] - xs[i - 1]) - 2 * rad - 8
            d.line([(xs[i] - rad - 4, y), (xs[i] - rad - 4 - span * lit, y)],
                   fill=(*EMERALD, int(230 * a)), width=3)
            # Mirrored chevron: gradient travels right to left.
            ax0 = xs[i - 1] + rad + 18
            d.line([(ax0 + 13, y - 8), (ax0, y), (ax0 + 13, y + 8)],
                   fill=(*EMERALD, int(255 * a * lit)), width=3, joint="curve")
    draw_text(d, (W / 2 - 170, y_neuron + 168), "gradient flows back", font(26, True),
              fill=EMERALD, alpha=a * clamp((t - 2.6) / 0.8))

    # Fact cards.
    fa = a * clamp((t - 4.2) / 0.9)
    cards = [
        ("pure NumPy", "no accelerator needed", CYAN),
        ("Adam + mini-batches", "hand-derived gradients", AMBER),
        ("4 / 4 CI jobs", "py3.10 — 3.13, every commit", EMERALD),
    ]
    cwid = 500
    gap = 40
    total = cwid * 3 + gap * 2
    cx0 = W / 2 - total / 2
    for i, (head, sub, color) in enumerate(cards):
        bx = cx0 + i * (cwid + gap)
        rounded_card(img, d, (bx, 760, bx + cwid, 900), radius=20, alpha=fa, outline=color)
        draw_text(d, (bx + 28, 786), head, font(32, True), fill=color, alpha=fa)
        draw_text(d, (bx + 28, 838), sub, font(24), fill=MUTED, alpha=fa)


# ================================================================== S8 results
def s8_results(img, d, p, t, dur):
    a = window_alpha(t, dur)

    centre(d, 84, "Same data. Same network. Same test.",
           fit_font(d, "Same data. Same network. Same test.", 1400, 62), fill=WHITE, alpha=a)
    centre(d, 168, "Accuracy for each encoding, through one trained spiking network.",
           font(30), fill=MUTED, alpha=a * clamp((t - 0.4) / 0.8))

    rows = [
        ("Latency", 1.000, 320, EMERALD),
        ("Delta", 0.981, 61, CYAN),
        ("Threshold", 0.887, 20, VIOLET),
        ("Rate", 0.688, 48, AMBER),
        ("Population", 0.669, 1410, ROSE),
    ]

    x_lab, x_bar0, x_bar1 = 300, 640, 1480
    top = 290
    slot = 112

    # Reference lines.
    for frac, label in [(0.25, "25%"), (0.5, "50%"), (0.75, "75%"), (1.0, "100%")]:
        x = x_bar0 + (x_bar1 - x_bar0) * frac
        d.line([(x, top - 6), (x, top + slot * len(rows) - 26)],
               fill=(*DIM, int(90 * a)), width=1)
        draw_text(d, (x, top + slot * len(rows) + 2), label, font(20), fill=DIM, anchor="ma", alpha=a)

    for i, (name, acc, events, color) in enumerate(rows):
        grow = ease_out(clamp((t - 0.8 - i * 0.55) / 1.2))
        y = top + slot * i + 26
        draw_text(d, (x_lab, y - 6), name, font(36, True), fill=WHITE, alpha=a)
        draw_text(d, (x_lab, y + 40), f"{events:,} events", font(22), fill=MUTED, alpha=a * 0.9)

        w = (x_bar1 - x_bar0) * acc * grow
        if w > 4:
            d.rounded_rectangle((x_bar0, y, x_bar0 + w, y + 52), radius=12,
                                fill=(*color, int(238 * a)))
        val = acc * clamp(grow)
        draw_text(d, (x_bar0 + w + 18, y + 4), f"{val:.3f}", font(34, True), fill=color,
                  alpha=a * clamp(grow * 1.5))

    # Callout on the leader.
    ca = a * clamp((t - 3.9) / 0.9)
    rounded_card(img, d, (1180, 232, 1740, 316), radius=18, alpha=ca * 0.9, fill=(14, 40, 34), outline=EMERALD)
    draw_text(d, (1206, 250), "100% accuracy, 320 events", font(26, True), fill=EMERALD, alpha=ca)


# ================================================================== S9 finding
def s9_finding(img, d, p, t, dur):
    a = window_alpha(t, dur)

    centre(d, 92, "The encoding choice is the biggest lever",
           fit_font(d, "The encoding choice is the biggest lever", 1500, 66), fill=WHITE, alpha=a)
    centre(d, 182, "Measured on one dataset, one network, one seed.",
           font(30), fill=MUTED, alpha=a * clamp((t - 0.4) / 0.8))

    stats = [
        ("33.1", "points", "accuracy spread across the five encoders", EMERALD),
        ("19.3x", "factor", "spike-count spread across the five encoders", CYAN),
        ("7.5x", "factor", "event reduction from one timestep change", AMBER),
    ]
    cwid, gap = 500, 45
    total = cwid * 3 + gap * 2
    x0 = W / 2 - total / 2
    y0 = 280

    for i, (big, unit, label, color) in enumerate(stats):
        ba = a * clamp((t - 0.7 - i * 0.7) / 0.8)
        bx = x0 + i * (cwid + gap)
        rounded_card(img, d, (bx, y0, bx + cwid, y0 + 330), radius=26, alpha=ba,
                     outline=color, glow=color if ba > 0.6 else None)
        f_big = font(104, True)
        wb = text_width(d, big, f_big)
        d.text((bx + cwid / 2 - wb / 2, y0 + 40), big, font=f_big, fill=(*color, int(255 * ba)))
        wu = text_width(d, unit, font(26, True))
        d.text((bx + cwid / 2 - wu / 2, y0 + 160), unit, font=font(26, True), fill=(*MUTED, int(255 * ba)))
        # Wrapped label.
        f_l = font(24)
        words, line, lines = label.split(), "", []
        for wd in words:
            trial = (line + " " + wd).strip()
            if text_width(d, trial, f_l) > cwid - 60:
                lines.append(line)
                line = wd
            else:
                line = trial
        lines.append(line)
        for k, ln in enumerate(lines):
            wln = text_width(d, ln, f_l)
            d.text((bx + cwid / 2 - wln / 2, y0 + 210 + k * 32), ln, font=f_l,
                   fill=(*MUTED, int(255 * ba)))

    # The insight.
    ia = a * clamp((t - 3.2) / 1.0)
    hairline(d, 360, 1560, 692, alpha=ia * 0.6)
    centre(d, 730, "Rate coding discards timing.", font(46, True), fill=AMBER, alpha=ia)
    centre(d, 800, "A spiking network runs on exactly that timing.", font(46, True),
           fill=EMERALD, alpha=ia)
    centre(d, 884, "So the default encoder is the weakest match for the hardware — and this is a "
                   "tool built to show you that, not hide it.", font(28), fill=MUTED, alpha=ia)


# ================================================================== S10 repro
def s10_repro(img, d, p, t, dur):
    a = window_alpha(t, dur)

    centre(d, 84, "Every number here, you can rebuild",
           fit_font(d, "Every number here, you can rebuild", 1400, 64), fill=WHITE, alpha=a)

    items = [
        ("Seed recorded", "the exact random state"),
        ("Dataset fingerprint", "content hash of the input"),
        ("Resolved parameters", "every value after tuning"),
        ("Bit-for-bit rebuild", "a test asserts it"),
    ]
    for i, (head, sub) in enumerate(items):
        ia = a * clamp((t - 0.6 - i * 0.62) / 0.6)
        y = 220 + i * 96
        d.rounded_rectangle((300, y, 346, y + 46), radius=10, fill=(*EMERALD, 30),
                            outline=(*EMERALD, 170), width=2)
        p_ = clamp((t - 0.85 - i * 0.62) / 0.4)
        if p_ > 0:
            d.line([(312, y + 24), (322, y + 34), (338, y + 14)],
                   fill=(*EMERALD, int(255 * p_)), width=4, joint="curve")
        draw_text(d, (376, y - 2), head, font(34, True), fill=WHITE, alpha=ia)
        draw_text(d, (376, y + 40), sub, font(23), fill=MUTED, alpha=ia)

    # Numbers column.
    na = a * clamp((t - 2.6) / 0.9)
    stats = [("265", "tests passing"), ("4", "Python versions"), ("52", "public names")]
    for i, (big, label) in enumerate(stats):
        y = 250 + i * 132
        d.text((1160, y), big, font=font(64, True), fill=(*WHITE, int(255 * na)))
        d.text((1160, y + 74), label, font=font(24), fill=(*MUTED, int(255 * na)))

    # CLI card.
    ca = a * clamp((t - 3.6) / 0.9)
    rounded_card(img, d, (1080, 660, 1700, 800), radius=20, alpha=ca, fill=(10, 15, 28), outline=CYAN_DIM)
    draw_text(d, (1110, 686), "$", font(26, True), fill=EMERALD, alpha=ca)
    draw_text(d, (1146, 686), "s2s optimize data.npz \\", font(24), fill=CYAN, alpha=ca)
    draw_text(d, (1146, 722), "    --encoder delta --trials 40", font(24), fill=CYAN, alpha=ca)
    draw_text(d, (1110, 762), "→ best config + full report", font(22), fill=MUTED, alpha=ca)

    ba = a * clamp((t - 4.6) / 0.9)
    centre(d, 866, "Python API and command line. One model, two entry points.",
           font(34, True), fill=WHITE, alpha=ba)


# ================================================================== S11 close
def s11_close(img, d, p, t, dur):
    a = window_alpha(t, dur, 0.6, 0.9)

    pulse = 0.30 + 0.05 * math.sin(t * 1.3)
    img.paste(_glow_cache("cyan_big", 460, CYAN), (W // 2 - 460, 400 - 460),
              _mask("cyan_big", 460, CYAN, pulse * a))

    spike_raster(d, (200, 820, W - 200, 1030), seed=44, reveal=1.0,
                 rows=14, cols=100, density=0.09, color=(20, 88, 108))

    centre_tracked(d, 250, "SENSOR2SPIKE", font(24, True), fill=CYAN, tracking=12, alpha=a)
    f_big = font(140, True)
    w = text_width(d, "Sensor2Spike", f_big)
    d.text((W / 2 - w / 2, 300), "Sensor2Spike", font=f_big, fill=(*WHITE, int(255 * a)))

    line = "From raw sensor data to a spike-based decision."
    centre(d, 500, line, font(42), fill=MUTED, alpha=a * clamp((t - 0.5) / 0.9))

    ra = a * clamp((t - 1.1) / 0.9)
    rounded_card(img, d, (W / 2 - 560, 610, W / 2 + 560, 720), radius=20, alpha=ra,
                 fill=(10, 16, 30), outline=CYAN_DIM)
    repo = "github.com/katepallewarprathmesh-sketch/sensor2spike"
    fr = font(30, True)
    wr = text_width(d, repo, fr)
    d.text((W / 2 - wr / 2, 646), repo, font=fr, fill=(*CYAN, int(255 * ra)))

    ba = a * clamp((t - 1.8) / 0.9)
    badges = ["MIT licensed", "Python 3.10+", "265 tests"]
    widths = [text_width(d, b, font(24, True)) + 40 for b in badges]
    gap = 20
    total = sum(widths) + gap * (len(badges) - 1)
    x = W / 2 - total / 2
    for label, bw in zip(badges, widths):
        badge(d, x, 762, label, EMERALD, alpha=ba * 0.9)
        x += bw + gap


# ================================================================== glow cache
_GLOW_IMG: dict = {}
_GLOW_MASK: dict = {}


def _glow_cache(key, radius, color):
    if key not in _GLOW_IMG:
        size = radius * 2
        y, x = np.ogrid[-radius:radius, -radius:radius]
        dist = np.sqrt(x * x + y * y) / radius
        alpha = (np.clip(1.0 - dist, 0.0, 1.0) ** 2.3 * 255.0).astype(np.uint8)
        arr = np.zeros((size, size, 4), dtype=np.uint8)
        arr[..., 0], arr[..., 1], arr[..., 2] = color
        arr[..., 3] = alpha
        _GLOW_IMG[key] = Image.fromarray(arr, "RGBA")
    return _GLOW_IMG[key]


def _mask(key, radius, color, strength):
    level = int(round(clamp(strength) * 18))
    ck = (key, level)
    if ck not in _GLOW_MASK:
        base = _glow_cache(key, radius, color)
        scale = level / 18.0 if level > 0 else 0.0
        arr = np.array(base)
        arr[..., 3] = (arr[..., 3] * scale).astype(np.uint8)
        _GLOW_MASK[ck] = Image.fromarray(arr, "RGBA")
    return _GLOW_MASK[ck]


SCENES = {
    "s1_title": s1_title,
    "s2_problem": s2_problem,
    "s3_gap": s3_gap,
    "s4_pipeline": s4_pipeline,
    "s5_encoders": s5_encoders,
    "s6_energy": s6_energy,
    "s7_training": s7_training,
    "s8_results": s8_results,
    "s9_finding": s9_finding,
    "s10_repro": s10_repro,
    "s11_close": s11_close,
}
