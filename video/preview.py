import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from kit import *
from PIL import Image, ImageDraw

bg = make_background()
glow = make_glow(300, CYAN, 0.5)
img = bg.copy()
img.paste(glow, (W//2-300, 250-300), glow)
draw = ImageDraw.Draw(img)
dot_grid(img, spacing=72, alpha=12)
draw = ImageDraw.Draw(img)

# spike field behind
spike_raster(draw, (120, 700, W-120, 1010), seed=3, reveal=1.0, rows=22, cols=150,
             density=0.13, color=(20, 90, 110))

f_small = font(28, True)
f_title = font(132, True)
f_tag = font(44)
f_body = font(34)

tracked_text(draw, (W//2, 300), "SENSOR2SPIKE", f_small, fill=CYAN, tracking=14, alpha=1.0)
# need centered -- compute width
w = sum(text_width(draw, c, f_small) for c in "SENSOR2SPIKE") + 14*11
draw.text((W//2 - w/2, 300), "SENSOR2SPIKE", font=f_small, fill=CYAN)
tw = text_width(draw, "Sensor2Spike", f_title)
draw.text((W//2 - tw/2, 360), "Sensor2Spike", font=f_title, fill=WHITE)
tag = "Turn raw sensor streams into spikes."
tw2 = text_width(draw, tag, f_tag)
draw.text((W//2 - tw2/2, 530), tag, font=f_tag, fill=MUTED)

img.save("/home/user/video/out/preview_title.png")
print("saved")
