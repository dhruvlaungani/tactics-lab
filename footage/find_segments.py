"""Find continuous wide-angle stretches in a match video (no cuts, mostly pitch visible).

  python footage/find_segments.py videos/match.mp4 [--min-seconds 15]

Prints candidate segments and writes outputs/segments_<video>.jpg, a contact sheet with
three frames (start, middle, end) per segment. Check it before tracking: a slow crossfade
into a replay or a close-up on grass can pass the automatic test.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--min-seconds", type=float, default=15)
ap.add_argument("--min-green", type=float, default=0.45, help="share of frame that must be pitch")
ap.add_argument("--samples-per-second", type=int, default=5)
args = ap.parse_args()

cap = cv2.VideoCapture(args.video)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
step = max(1, int(round(fps / args.samples_per_second)))

rows, prev, i = [], None, 0
while cap.grab():
    if i % step == 0:
        _, frame = cap.retrieve()
        hsv = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2HSV)
        green = ((hsv[..., 0] > 35) & (hsv[..., 0] < 85) & (hsv[..., 1] > 60)).mean()
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        cut = prev is not None and cv2.compareHist(prev, hist, cv2.HISTCMP_BHATTACHARYYA) > 0.35
        prev = hist
        rows.append((i / fps, green, cut))
    i += 1

segments, start, greens = [], 0.0, []
for t, green, cut in rows:
    if cut:
        segments.append((start, t, float(np.mean(greens)) if greens else 0.0))
        start, greens = t, []
    greens.append(green)
segments.append((start, rows[-1][0], float(np.mean(greens))))

keep = [s for s in segments if s[1] - s[0] >= args.min_seconds and s[2] >= args.min_green]
keep.sort(key=lambda s: s[0])

fmt = lambda t: f"{int(t // 60)}:{t % 60:04.1f}"
print(f"{'start':>8} {'end':>8} {'secs':>5} {'pitch':>6}   (start_s for clips.csv)")
for a, b, g in keep:
    print(f"{fmt(a):>8} {fmt(b):>8} {b - a:5.0f} {g:6.0%}   {a:.1f}")

if keep:
    tiles = []
    for a, b, _ in keep:
        row = []
        for t in (a + 0.5, (a + b) / 2, b - 0.5):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            frame = cv2.resize(frame if ok else np.zeros((360, 640, 3), np.uint8), (480, 270))
            cv2.putText(frame, fmt(t), (10, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            row.append(frame)
        tiles.append(np.hstack(row))
    out = ROOT / "outputs" / f"segments_{Path(args.video).stem[:40]}.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), np.vstack(tiles))
    print("contact sheet:", out.relative_to(ROOT))
