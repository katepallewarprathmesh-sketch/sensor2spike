"""Purpose-built README poster: clean title, play button, one-line hook.

Writes straight into the repo (the only copy). video/ is a build tool, not a
place to keep a duplicate of a file that already lives in version control.
"""
import sys
sys.path.insert(0, "/home/user/video")
from PIL import Image, ImageDraw
from kit import (make_background, dot_grid, spike_raster, font, text_width, tracked_text,
                 CYAN, WHITE, MUTED, AMBER)

OUT = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "docs" / "video-poster.webp")

img = make_background()
dot_grid(img, spacing=76, alpha=10)
W, H = img.size
d = ImageDraw.Draw(img, "RGBA")

# Faint raster across the lower third.
spike_raster(d, (150, 830, W - 150, 1040), seed=71, reveal=1.0, rows=12, cols=105,
             density=0.085, color=(22, 92, 112))

# Eyebrow.
label = "SENSOR2SPIKE"
f_small = font(24, True)
tw = sum(text_width(d, c, f_small) for c in label) + 12 * (len(label) - 1)
tracked_text(d, (W / 2 - tw / 2, 250), label, f_small, fill=CYAN, tracking=12)

# Title.
f_big = font(126, True)
wt = text_width(d, "Sensor2Spike", f_big)
d.text((W / 2 - wt / 2, 296), "Sensor2Spike", font=f_big, fill=WHITE)

# Hook line.
hook = "Find the encoding that gives you the accuracy you need for the fewest spikes."
f_hook = font(36)
wh = text_width(d, hook, f_hook)
d.text((W / 2 - wh / 2, 468), hook, font=f_hook, fill=MUTED)

# Play button.
cx, cy = W // 2, 640
r = 74
d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(10, 14, 26, 205), outline=(*CYAN, 235), width=4)
d.ellipse((cx - r + 11, cy - r + 11, cx + r - 11, cy + r - 11), outline=(*CYAN, 65), width=2)
d.polygon([(cx - 21, cy - 33), (cx + 36, cy), (cx - 21, cy + 33)], fill=(*CYAN, 245))

# Caption.
cap = "Watch the 3-minute overview"
f_cap = font(42, True)
wc = text_width(d, cap, f_cap)
d.text((cx - wc / 2, cy + r + 34), cap, font=f_cap, fill=WHITE)

sub = "11 scenes  ·  every number measured from this repository"
f_sub = font(26)
ws = text_width(d, sub, f_sub)
d.text((cx - ws / 2, cy + r + 92), sub, font=f_sub, fill=(*MUTED, 220))

# WebP, not PNG: the background carries film grain, which costs ~2 MB as PNG
# and 68 KB as WebP at visually identical quality.
img.convert("RGB").save(OUT, "WEBP", quality=88, method=6)
print(f"poster: {OUT} {img.size[0]}x{img.size[1]}")
