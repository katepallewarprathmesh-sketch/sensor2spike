import sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from kit import *
from scenes import SCENES
from PIL import Image, ImageDraw

import os
os.makedirs("out", exist_ok=True)
script = json.load(open("script.json"))
bg = make_background()
dot = bg.copy(); dot_grid(dot, spacing=76, alpha=10)
base = dot

for sc in script["scenes"]:
    sid = sc["id"]
    dur = 16.0
    for frac, name in [(0.62, "mid")]:
        img = base.copy()
        d = ImageDraw.Draw(img, 'RGBA')
        SCENES[sid](img, d, frac, dur*frac, dur)
        img.save(f"out/still_{sid}.png")
print("stills done")
