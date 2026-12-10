"""Burn tracking overlays into a normal video you can play anywhere.

  python footage/render.py <clip>  [--no-links] [--trail 2]

Reads viewer/clips/<name>.{mp4,json}; writes outputs/<name>_tracked.mp4 with:
  - coloured ellipse under each player's feet (team colour) + ID tag
  - trail line of where each player ran in the last N seconds (off-ball movement)
  - lines linking each player to their 2 nearest teammates (team shape)
  - ball marker
"""
import argparse
import json
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--trail", type=float, default=2.0, help="seconds of trail behind each player")
ap.add_argument("--no-links", action="store_true", help="hide teammate links")
args = ap.parse_args()

d = json.loads((ROOT / "viewer/clips" / f"{args.name}.json").read_text())
cap = cv2.VideoCapture(str(ROOT / "viewer/clips" / f"{args.name}.mp4"))
fps, W, H = d["fps"], d["width"], d["height"]
out_path = ROOT / "outputs" / f"{args.name}_tracked.mp4"
OUT_W = 1280
OUT_H = int(H * OUT_W / W)
S = OUT_W / W  # tracking coordinates are in source pixels; drawing happens at output size
vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"avc1"), fps, (OUT_W, OUT_H))


def line(img, pts, colour, width, edge=True):
    """Solid anti-aliased polyline, optionally with a dark edge so it reads on grass. pts in source pixels."""
    p = np.round(np.asarray(pts, float) * S * 16).astype(np.int32).reshape(-1, 1, 2)  # 4-bit subpixel
    if edge:
        cv2.polylines(img, [p], False, (20, 20, 20), width + 2, cv2.LINE_AA, shift=4)
    cv2.polylines(img, [p], False, colour, width, cv2.LINE_AA, shift=4)


def smooth(pts, k=11):
    """Moving average along a trail; removes frame-to-frame jitter in the foot position."""
    if len(pts) <= k:
        return pts
    pad = np.pad(pts, ((k // 2, k // 2), (0, 0)), mode="edge")
    kern = np.ones(k) / k
    return np.column_stack([np.convolve(pad[:, j], kern, mode="valid") for j in range(2)])


def vivid(rgb):
    """Detected shirt colours are washed out by light/shadow: boost saturation + brightness for display. Returns BGR."""
    hsv = cv2.cvtColor(np.uint8([[rgb[::-1]]]), cv2.COLOR_BGR2HSV)[0, 0].astype(int)
    hsv[1], hsv[2] = max(hsv[1], 200), max(hsv[2], 230)
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0])


COL = {"A": vivid(d["teams"]["A"]), "B": vivid(d["teams"]["B"])}
# only the two teams' outfield players are drawn; goalkeepers, substitutes, officials
# and coaches are tracked as "other" and left out (see tactics/teams.py)
trails = defaultdict(lambda: deque(maxlen=int(args.trail * fps)))
last_seen = {}
prev_gray = None


def camera_motion(prev_gray, gray, boxes):
    """2x3 affine for how the camera moved between frames, from background corners (players masked out)."""
    mask = np.full(gray.shape, 255, np.uint8)
    for x1, y1, x2, y2 in boxes:
        mask[max(0, int(y1) - 10):int(y2) + 10, max(0, int(x1) - 10):int(x2) + 10] = 0
    h, w = mask.shape  # TV graphics stay fixed on screen and would say "camera didn't move": ignore them
    mask[: int(0.14 * h), : int(0.25 * w)] = 0   # scoreboard
    mask[: int(0.16 * h), int(0.88 * w):] = 0    # club badge
    p0 = cv2.goodFeaturesToTrack(prev_gray, 400, 0.01, 12, mask=mask)
    if p0 is None or len(p0) < 10:
        return None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None)
    good = st.ravel() == 1
    if good.sum() < 10:
        return None
    M, _ = cv2.estimateAffinePartial2D(p0[good], p1[good], method=cv2.RANSAC)
    return M

for i, f in enumerate(d["frames"]):
    ok, frame = cap.read()
    if not ok:
        break
    f = {**f, "players": [p for p in f["players"] if d["team_of"].get(str(p["id"])) in COL]}
    gray = cv2.cvtColor(cv2.resize(frame, (W // 2, H // 2)), cv2.COLOR_BGR2GRAY)
    if prev_gray is not None:
        M = camera_motion(prev_gray, gray, [np.array(p["box"]) / 2 for p in f["players"]])
        if M is not None:
            M[:, 2] *= 2  # computed at half resolution
            for pid, tr in trails.items():
                pts = cv2.transform(np.float32(tr).reshape(-1, 1, 2), M).reshape(-1, 2)
                trails[pid] = deque([tuple(p) for p in pts], maxlen=tr.maxlen)
    prev_gray = gray
    team_pts = defaultdict(list)
    for p in f["players"]:
        pid, team = p["id"], d["team_of"].get(str(p["id"]), "other")
        x, y = p["foot"]
        trails[pid].append((float(x), float(y)))
        last_seen[pid] = i
        if team in ("A", "B"):
            team_pts[team].append((x, y))
    # drop trails of players not seen for a second
    for pid in [k for k, v in last_seen.items() if i - v > fps]:
        trails.pop(pid, None), last_seen.pop(pid)

    frame = cv2.resize(frame, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)

    # teammate links: each player to their 2 nearest teammates, each pair drawn once
    if not args.no_links:
        for team, pts in team_pts.items():
            P = np.array(pts, float)
            pairs = set()
            for a in range(len(P)):
                dist = np.linalg.norm(P - P[a], axis=1)
                pairs |= {tuple(sorted((a, int(b)))) for b in np.argsort(dist)[1:3] if dist[b] < W * 0.25}
            for a, b in pairs:
                line(frame, [P[a], P[b]], COL[team], 2, edge=False)

    # trails: smoothed and solid
    visible = {p["id"] for p in f["players"]}
    for pid, tr in trails.items():
        if pid not in visible or len(tr) < 3:
            continue
        team = d["team_of"].get(str(pid), "other")
        pts = smooth(np.array(tr))
        line(frame, pts, COL[team], 3)

    # foot ellipses + ID tags on top, fully opaque
    for p in f["players"]:
        team = d["team_of"].get(str(p["id"]), "other")
        x1, y1, x2, y2 = (int(v * S) for v in p["box"])
        cx, w = (x1 + x2) // 2, max(10, x2 - x1)
        axes = (w // 2 + 3, max(4, w // 5))
        cv2.ellipse(frame, (cx, y2), axes, 0, -40, 220, (20, 20, 20), 4, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, y2), axes, 0, -40, 220, COL[team], 2, cv2.LINE_AA)
        label = str(p["id"])
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (cx - tw // 2 - 4, y2 + 8), (cx + tw // 2 + 4, y2 + 12 + th), COL[team], -1)
        cv2.putText(frame, label, (cx - tw // 2, y2 + 10 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    if f["ball"]:
        bx, by = (int(v * S) for v in f["ball"])
        tri = np.array([[bx, by - 10], [bx - 6, by - 21], [bx + 6, by - 21]])
        cv2.fillPoly(frame, [tri], (255, 255, 255), cv2.LINE_AA)
        cv2.polylines(frame, [tri], True, (0, 0, 0), 2, cv2.LINE_AA)
    vw.write(frame)

vw.release()
print("saved", out_path.relative_to(ROOT))
