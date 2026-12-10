"""Burn tracking overlays into a normal video you can play anywhere.

  python footage/render.py <clip>  [--no-links] [--trail 2]

Reads viewer/clips/<name>.{mp4,json}; writes outputs/<name>_tracked.mp4 with:
  - coloured ellipse under each player's feet (team colour) + ID tag
  - trail line of where each player ran in the last N seconds (off-ball movement)
  - thin lines linking each player to their 2 nearest teammates (team shape)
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
vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"avc1"), fps, (OUT_W, int(H * OUT_W / W)))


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
    over = frame.copy()
    gray = cv2.cvtColor(cv2.resize(frame, (W // 2, H // 2)), cv2.COLOR_BGR2GRAY)
    if prev_gray is not None:
        M = camera_motion(prev_gray, gray, [np.array(p["box"]) / 2 for p in f["players"]])
        if M is not None:
            M[:, 2] *= 2  # computed at half resolution
            for pid, tr in trails.items():
                pts = cv2.transform(np.float32(tr).reshape(-1, 1, 2), M).reshape(-1, 2)
                trails[pid] = deque([tuple(map(int, p)) for p in pts], maxlen=tr.maxlen)
    prev_gray = gray
    team_pts = defaultdict(list)
    for p in f["players"]:
        pid, team = p["id"], d["team_of"].get(str(p["id"]), "other")
        x, y = map(int, p["foot"])
        trails[pid].append((x, y))
        last_seen[pid] = i
        if team in ("A", "B"):
            team_pts[team].append((x, y))
    # drop trails of players not seen for a second
    for pid in [k for k, v in last_seen.items() if i - v > fps]:
        trails.pop(pid, None), last_seen.pop(pid)

    # teammate links (on translucent layer)
    if not args.no_links:
        for team, pts in team_pts.items():
            P = np.array(pts)
            for a in range(len(P)):
                dist = np.linalg.norm(P - P[a], axis=1)
                for b in np.argsort(dist)[1:3]:
                    if dist[b] < W * 0.25:
                        cv2.line(over, tuple(P[a]), tuple(P[b]), COL[team], 2, cv2.LINE_AA)

    # trails: fade from old to new
    visible = {p["id"] for p in f["players"]}
    for pid, tr in trails.items():
        if pid not in visible:
            continue
        team = d["team_of"].get(str(pid), "other")
        pts = list(tr)
        for k in range(1, len(pts)):
            thick = 1 + int(4 * k / len(pts))
            cv2.line(over, pts[k - 1], pts[k], COL[team], thick, cv2.LINE_AA)

    frame = cv2.addWeighted(over, 0.55, frame, 0.45, 0)

    # foot ellipses + ID tags on top, fully opaque
    for p in f["players"]:
        team = d["team_of"].get(str(p["id"]), "other")
        x1, y1, x2, y2 = map(int, p["box"])
        cx, w = (x1 + x2) // 2, max(12, x2 - x1)
        cv2.ellipse(frame, (cx, y2), (w // 2 + 4, max(5, w // 5)), 0, -40, 220, COL[team], 3, cv2.LINE_AA)
        label = str(p["id"])
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (cx - tw // 2 - 4, y2 + 8), (cx + tw // 2 + 4, y2 + 12 + th), COL[team], -1)
        cv2.putText(frame, label, (cx - tw // 2, y2 + 10 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    if f["ball"]:
        bx, by = map(int, f["ball"])
        tri = np.array([[bx, by - 14], [bx - 9, by - 30], [bx + 9, by - 30]])
        cv2.fillPoly(frame, [tri], (255, 255, 255), cv2.LINE_AA)
        cv2.polylines(frame, [tri], True, (0, 0, 0), 2, cv2.LINE_AA)
    vw.write(cv2.resize(frame, (OUT_W, int(H * OUT_W / W)), interpolation=cv2.INTER_AREA))

vw.release()
print("saved", out_path.relative_to(ROOT))
