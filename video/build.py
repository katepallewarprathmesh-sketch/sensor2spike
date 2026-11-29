"""Render the Sensor2Spike product film: frames -> per-scene mp4 -> concatenated master.

Design notes:
  * Each scene is encoded as its own video+audio pair, then joined with the
    concat demuxer.  Re-rendering one scene does not disturb the others.
  * Scene length is driven by its narration clip, so the visuals always fit the
    voice instead of the other way round.
  * Frames are piped straight into ffmpeg (rawvideo) -- no PNG spill on disk.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import imageio_ffmpeg
from PIL import Image, ImageDraw

from kit import FPS, H, W, dot_grid, make_background
from scenes import SCENES

HERE = Path(__file__).parent
AUDIO = HERE / "audio"
SCENES_DIR = HERE / "build"
FF = imageio_ffmpeg.get_ffmpeg_exe()

LEAD = 0.55   # breathing room before the voice starts
TAIL = 0.85   # and after it stops


def audio_duration(path: Path) -> float:
    out = subprocess.run([FF, "-i", str(path), "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    m = re.search(r"time=(\d+):(\d+):(\d+\.\d+)", out)
    if not m:
        raise RuntimeError(f"could not read duration of {path}")
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def background() -> Image.Image:
    bg = make_background()
    dot_grid(bg, spacing=76, alpha=10)
    return bg


def render_scene(scene: dict, dur: float, out_path: Path, silent: bool = False) -> None:
    renderer = SCENES[scene["id"]]
    base = background()
    total = max(int(round(dur * FPS)), 1)

    cmd = [
        FF, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS), "-i", "-",
    ]
    audio_path = AUDIO / scene["audio"]
    if silent or not audio_path.exists():
        cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-shortest"]
    else:
        cmd += ["-ss", "0", "-i", str(audio_path)]
    cmd += [
        "-c:v", "libx264", "-preset", "medium", "-crf", "19",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-af", "adelay=600|600,apad,aformat=channel_layouts=stereo",   # hold the voice under the lead-in
        "-t", f"{dur:.3f}",
        str(out_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for i in range(total):
            t = i / FPS
            img = base.copy()
            d = ImageDraw.Draw(img, "RGBA")
            renderer(img, d, t / dur, t, dur)
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode()
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg failed for {scene['id']}:\n{err[-1500:]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="render just these scene ids")
    ap.add_argument("--out", default=str(HERE / "out" / "Sensor2Spike.mp4"))
    ap.add_argument("--scale", type=float, default=1.0, help="playback stretch for review")
    args = ap.parse_args()

    script = json.loads((HERE / "script.json").read_text())
    SCENES_DIR.mkdir(parents=True, exist_ok=True)

    plan, total = [], 0.0
    for index, scene in enumerate(script["scenes"], start=1):
        scene["audio"] = f"s{index:02d}.mp3"
        if args.only and scene["id"] not in args.only:
            continue
        ap_path = AUDIO / scene["audio"]
        if ap_path.exists():
            dur = LEAD + audio_duration(ap_path) + TAIL
        elif scene.get("duration"):
            dur = float(scene["duration"])
            print(f"  · {scene['id']} is a silent outro ({dur:.1f}s)")
        else:
            dur = 14.0
            print(f"  ! no audio for {scene['id']} -- using a silent 14 s placeholder")
        plan.append((scene, dur))
        total += dur

    print(f"Rendering {len(plan)} scenes, {total:.1f}s total "
          f"({int(total * FPS)} frames at {FPS} fps)")

    segments = []
    for scene, dur in plan:
        seg = SCENES_DIR / f"{scene['id']}.mp4"
        if seg.exists() and not args.only:
            seg.unlink()
        print(f"  {scene['id']:14} {dur:5.1f}s  {int(dur * FPS):4d} frames -> {seg.name}")
        render_scene(scene, dur, seg, silent=not (AUDIO / scene["audio"]).exists())
        segments.append(seg)

    if args.only:
        print("partial render complete (no master)")
        return 0

    listing = SCENES_DIR / "concat.txt"
    listing.write_text("".join(f"file '{s.name}'\n" for s in segments))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Re-encode on concat so timestamps and audio stay uniform across cuts.
    subprocess.run(
        [FF, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
         "-i", str(listing), "-c:v", "libx264", "-preset", "slow", "-crf", "20",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
         "-af", "loudnorm=I=-16:TP=-1.5:LRA=11,aformat=channel_layouts=stereo", str(out)],
        check=True,
    )
    print(f"\nMaster written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
