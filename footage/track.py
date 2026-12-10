"""Footage -> player tracks.

  python footage/track.py videos/match.mp4 --start 272.9 --end 314.7 --name ars_mci_0432 \
      --kit-a "#c8102e" --kit-b "#98c5e9"

1. YOLO detects people and the ball in every frame.
2. ByteTrack links detections over time into tracks with stable IDs.
3. What each tracked person wears (shirt and shorts colours) decides their team (tactics/teams.py).
Writes viewer/clips/<name>.mp4 (browser-playable copy) and viewer/clips/<name>.json.
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import torch
from ultralytics import YOLO

from tactics import teams

PERSON, BALL = 0, 32  # COCO class ids


def to_browser_mp4(src, dst, max_frames, start_frame=0):
    """Re-encode any video OpenCV can read (mkv, webm, avi, HEVC...) to H.264 MP4 the viewer can play."""
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vw = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError("No H.264 encoder available; install ffmpeg (brew install ffmpeg)")
    n = 0
    while n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        vw.write(frame)
        n += 1
    cap.release()
    vw.release()

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--model", default="yolo11m.pt", help="yolo11n.pt = faster, yolo11x.pt = more accurate")
ap.add_argument("--end", type=float, default=None, help="end time in seconds (default: start + 60)")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--start", type=float, default=0, help="start time in seconds, e.g. 272 for 4:32")
ap.add_argument("--name", default=None, help="short name for the viewer")
ap.add_argument("--kit-a", default=None, help="team A shirt colour as hex, e.g. #c8102e")
ap.add_argument("--kit-b", default=None, help="team B shirt colour as hex")
args = ap.parse_args()

src = Path(args.video)
out_dir = Path(__file__).resolve().parent.parent / "viewer" / "clips"
out_dir.mkdir(parents=True, exist_ok=True)

info = sv.VideoInfo.from_video_path(str(src))
start_frame = int(args.start * info.fps)
max_frames = min((info.total_frames or 10**9) - start_frame, int(((args.end or args.start + 60) - args.start) * info.fps))
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MODELS = Path(__file__).resolve().parent.parent / "models"
MODELS.mkdir(exist_ok=True)
model = YOLO(str(MODELS / args.model))  # downloaded there on first use


def on_grass(frame, xyxy) -> bool:
    """True if the strip just below the feet is mostly pitch green (stewards, photographers
    and staff stand on the track around the pitch)."""
    x1, y1, x2, y2 = xyxy.astype(int)
    w = max(4, x2 - x1)
    strip = frame[y2: y2 + max(3, w // 3), max(0, x1 - w // 2): x2 + w // 2]
    if strip.size == 0:
        return True  # feet at the bottom edge of the frame: can't tell, assume pitch
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    return bool(((hsv[:, 0] > 30) & (hsv[:, 0] < 90) & (hsv[:, 1] > 40)).mean() > 0.5)


frames, samples, grass = [], {}, {}  # per track_id: kit features per detection, on-pitch flags
for i, frame in enumerate(sv.get_video_frames_generator(str(src), start=start_frame)):
    if i >= max_frames:
        break
    # YOLO detect + built-in ByteTrack (persist=True keeps IDs across frames)
    res = model.track(frame, persist=True, tracker=str(Path(__file__).with_name("bytetrack_football.yaml")), conf=args.conf,
                      classes=[PERSON, BALL], verbose=False, imgsz=1280, device=DEVICE)[0]
    det = sv.Detections.from_ultralytics(res)
    ball = det[det.class_id == BALL]
    people = det[det.class_id == PERSON]
    ids = people.tracker_id if people.tracker_id is not None else []  # no tracked people this frame
    players = []
    for xyxy, tid in zip(people.xyxy, ids):
        f = teams.torso_features(frame, xyxy)
        if f is not None:
            samples.setdefault(int(tid), []).append(f)
        grass.setdefault(int(tid), []).append(on_grass(frame, xyxy))
        x1, y1, x2, y2 = map(float, xyxy)
        players.append({"id": int(tid), "box": [x1, y1, x2, y2], "foot": [(x1 + x2) / 2, y2]})
    b = None
    if len(ball):
        x1, y1, x2, y2 = ball.xyxy[np.argmax(ball.confidence)]
        b = [float((x1 + x2) / 2), float((y1 + y2) / 2)]
    frames.append({"t": i / info.fps, "players": players, "ball": b})
    if i % 50 == 0:
        print(f"frame {i}/{max_frames}  players={len(players)}")

# --- team assignment from each track's median shirt colour ---
track_features = {t: teams.mean_features(s) for t, s in samples.items() if len(s) >= 3}
track_on_pitch = {t: round(float(np.mean(grass.get(t, [True]))), 2) for t in track_features}
team_of, team_rgb = teams.classify(track_features, args.kit_a, args.kit_b, track_on_pitch)

out = {"source": src.name, "start": args.start, "fps": info.fps, "width": info.width, "height": info.height,
       "kits": {"A": args.kit_a, "B": args.kit_b}, "teams": team_rgb,
       "team_of": {str(k): v for k, v in team_of.items()},
       "track_features": {str(k): v for k, v in track_features.items()},
       "track_on_pitch": {str(k): v for k, v in track_on_pitch.items()},
       "frames": frames}
name = args.name or src.stem
(out_dir / f"{name}.json").write_text(json.dumps(out))

# browser-playable copy of the segment (H.264)
dst = out_dir / f"{name}.mp4"
if shutil.which("ffmpeg"):
    import subprocess
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(args.start), "-i", str(src), "-t", str((args.end or args.start + 60) - args.start),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(dst)], check=True)
else:
    to_browser_mp4(src, dst, max_frames, start_frame)

idx_file = out_dir / "index.json"
idx = json.loads(idx_file.read_text()) if idx_file.exists() else []
if name not in idx:
    idx.append(name)
idx_file.write_text(json.dumps(idx))
n = {g: sum(v == g for v in team_of.values()) for g in ("A", "B", "other")}
print(f"done: {len(frames)} frames, tracks: team A {n['A']}, team B {n['B']}, other {n['other']}")
