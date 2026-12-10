"""Synthetic clip with known player positions (two 4-4-2s), for testing the viewer and
pitch calibration without footage: after calibrating on the four corners, the top-down
view should show both formations. Writes viewer/clips/demo_synthetic.{mp4,json}."""
import json
from pathlib import Path

import cv2
import numpy as np

out = Path(__file__).resolve().parent.parent / "viewer" / "clips"; out.mkdir(parents=True, exist_ok=True)
W, H, FPS, N = 1280, 720, 25, 25 * 12
# pitch metres -> image pixels (a fake broadcast-ish perspective)
src = np.float32([[0, 0], [105, 0], [105, 68], [0, 68]])
dst = np.float32([[230, 170], [1050, 170], [1260, 690], [20, 690]])
M = cv2.getPerspectiveTransform(src, dst)
proj = lambda pts: cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), M).reshape(-1, 2)

rng = np.random.default_rng(0)
f442 = [(8, 34), (25, 10), (22, 27), (22, 41), (25, 58), (42, 12), (40, 28), (40, 40), (42, 56), (55, 26), (55, 42)]
home = np.array(f442, float); away = np.array([(105 - x, y) for x, y in f442], float)
fourcc = cv2.VideoWriter_fourcc(*"avc1")
vw = cv2.VideoWriter(str(out / "demo_synthetic.mp4"), fourcc, FPS, (W, H))
assert vw.isOpened(), "no H.264 encoder"
frames = []
lines = [[(0, 0), (105, 0)], [(105, 0), (105, 68)], [(105, 68), (0, 68)], [(0, 68), (0, 0)], [(52.5, 0), (52.5, 68)],
         [(0, 13.84), (16.5, 13.84)], [(16.5, 13.84), (16.5, 54.16)], [(16.5, 54.16), (0, 54.16)],
         [(105, 13.84), (88.5, 13.84)], [(88.5, 13.84), (88.5, 54.16)], [(88.5, 54.16), (105, 54.16)]]
for i in range(N):
    t = i / FPS
    shift = 12 * np.sin(t / 2)  # both teams slide up and down the pitch together
    hp = home + [shift, 0] + rng.normal(0, .15, home.shape) + np.c_[np.zeros(11), 4 * np.sin(t + np.arange(11))]
    ap = away + [shift, 0] + np.c_[np.zeros(11), 4 * np.cos(t + np.arange(11))]
    ball = np.array([52.5 + shift + 20 * np.sin(t * 1.3), 34 + 18 * np.sin(t * 0.9)])
    img = np.full((H, W, 3), (40, 120, 50), np.uint8)
    for a, b in lines:
        p = proj([a, b]).astype(int); cv2.line(img, tuple(p[0]), tuple(p[1]), (230, 230, 230), 2)
    players = []
    for team, pts, col in (("A", hp, (7, 1, 239)), ("B", ap, (200, 80, 30))):
        for k, (u, v) in enumerate(pts):
            x, y = map(float, proj([(u, v)])[0]); h = 30 + 30 * (y - 170) / 520; w = h * .4
            cv2.rectangle(img, (int(x - w / 2), int(y - h)), (int(x + w / 2), int(y)), col, -1)
            pid = k + 1 if team == "A" else k + 12
            players.append({"id": pid, "box": [x - w / 2, y - h, x + w / 2, y], "foot": [float(x), float(y)]})
    bx, by = proj([ball])[0]; cv2.circle(img, (int(bx), int(by)), 5, (255, 255, 255), -1)
    cv2.putText(img, "SYNTHETIC TEST CLIP - not real footage", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    vw.write(img)
    frames.append({"t": t, "players": players, "ball": [float(bx), float(by)]})
vw.release()
json.dump({"source": "synthetic", "fps": FPS, "width": W, "height": H, "teams": {"A": [239, 1, 7], "B": [30, 80, 200]},
           "team_of": {str(i): "A" if i <= 11 else "B" for i in range(1, 23)}, "frames": frames},
          open(out / "demo_synthetic.json", "w"))
idx = out / "index.json"; names = json.loads(idx.read_text()) if idx.exists() else []
if "demo_synthetic" not in names: names.append("demo_synthetic")
idx.write_text(json.dumps(names)); print("wrote demo_synthetic")
