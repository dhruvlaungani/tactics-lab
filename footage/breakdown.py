"""Annotated breakdown of one passage of play: slow motion, pauses, and measurements in metres.

Usage: python footage/breakdown.py breakdowns/<name>.yaml
  -> outputs/breakdown_<name>.mp4   (video, not committed)
  -> outputs/breakdown_<name>.json  (the measurements shown in the video)

The YAML lists the clip, a pitch calibration in one frame, ball positions marked by eye
where the detector missed the ball, and a script of play / freeze steps
(see breakdowns/ars_mci_0845_regain.yaml).

Distances come from a homography fitted to pitch markings in the calibration frame.
Other frames are mapped onto that frame by tracking the camera's movement, so they are
most accurate close to the calibration frame and in the part of the pitch the markings
cover. Only players in view are counted.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT_W = 1280
FONT_PATHS = ["/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
RED, BLUE, YELLOW, WHITE, DARK = (46, 16, 200), (233, 197, 152), (60, 220, 255), (255, 255, 255), (25, 25, 25)


def font(size):
    for p in FONT_PATHS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def camera_step(prev_gray, gray, boxes):
    """3x3 affine mapping points in the previous frame to this frame (players masked out)."""
    mask = np.full(gray.shape, 255, np.uint8)
    for x1, y1, x2, y2 in boxes:
        mask[max(0, int(y1) - 10):int(y2) + 10, max(0, int(x1) - 10):int(x2) + 10] = 0
    h, w = mask.shape
    mask[: int(0.16 * h)] = 0  # scoreboard, badge and crowd
    p0 = cv2.goodFeaturesToTrack(prev_gray, 400, 0.01, 12, mask=mask)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None)
    good = st.ravel() == 1
    M, _ = cv2.estimateAffinePartial2D(p0[good], p1[good], method=cv2.RANSAC)
    return np.vstack([M, [0, 0, 1]])


class Breakdown:
    def __init__(self, spec_path):
        self.spec = yaml.safe_load(Path(spec_path).read_text())
        self.name = Path(spec_path).stem
        s = self.spec
        self.track = json.loads((ROOT / "viewer/clips" / f"{s['clip']}.json").read_text())
        self.video = ROOT / "viewer/clips" / f"{s['clip']}.mp4"
        self.fps = self.track["fps"]
        self.W, self.H = self.track["width"], self.track["height"]
        self.S = OUT_W / self.W
        self.OUT_H = int(self.H * self.S)
        self.team_of = dict(self.track["team_of"])
        for tid, team in (s.get("team_overrides") or {}).items():
            self.team_of[str(tid)] = team
        self.club = s.get("club", "A")
        self.opp = "B" if self.club == "A" else "A"
        self.ball = {int(k): v for k, v in (s.get("ball") or {}).items()}
        cal = np.float32(s["calibration"]["points"])
        self.H_cal, _ = cv2.findHomography(cal[:, :2], cal[:, 2:])
        self.cal_frame = s["calibration"]["frame"]
        self.fit_error = float(np.abs(cv2.perspectiveTransform(cal[:, None, :2], self.H_cal)[:, 0] - cal[:, 2:]).max())
        self._camera()

    # ---- geometry ----
    def _camera(self):
        """Homography image -> pitch for every frame between the first freeze and the calibration frame."""
        freezes = [st["freeze"] for st in self.spec["script"] if "freeze" in st]
        lo, hi = min(freezes + [self.cal_frame]), max(freezes + [self.cal_frame])
        cap = cv2.VideoCapture(str(self.video))
        steps, prev = {}, None
        for i in range(hi + 1):
            ok, frame = cap.read()
            if i < lo:
                continue
            gray = cv2.cvtColor(cv2.resize(frame, (self.W // 2, self.H // 2)), cv2.COLOR_BGR2GRAY)
            if prev is not None:
                boxes = [np.array(p["box"]) / 2 for p in self.track["frames"][i]["players"]]
                A = camera_step(prev, gray, boxes)
                half = np.diag([0.5, 0.5, 1.0])
                steps[i] = np.linalg.inv(half) @ A @ half  # full-resolution, frame i-1 -> i
            prev = gray
        self.H = {self.cal_frame: self.H_cal}
        to_cal = np.eye(3)
        for i in range(self.cal_frame, lo, -1):          # frames before the calibration frame
            to_cal = to_cal @ steps[i]
            self.H[i - 1] = self.H_cal @ to_cal
        to_cal = np.eye(3)
        for i in range(self.cal_frame + 1, hi + 1):       # frames after it
            to_cal = to_cal @ np.linalg.inv(steps[i])
            self.H[i] = self.H_cal @ to_cal

    def to_pitch(self, frame, pts):
        return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), self.H[frame]).reshape(-1, 2)

    def to_image(self, frame, pts):
        """Pitch metres -> output-video pixels."""
        img = cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), np.linalg.inv(self.H[frame])).reshape(-1, 2)
        return img * self.S

    def players(self, frame):
        out = []
        for p in self.track["frames"][frame]["players"]:
            team = self.team_of.get(str(p["id"]))
            if team in ("A", "B"):
                out.append({"id": p["id"], "team": team, "foot": p["foot"]})
        return out

    # ---- measurements ----
    def measure(self, frame):
        ps = self.players(frame)
        m = self.to_pitch(frame, [p["foot"] for p in ps])
        for p, xy in zip(ps, m):
            p["m"] = xy
        ball = self.to_pitch(frame, [self.ball[frame]])[0]
        for p in ps:
            p["d_ball"] = float(np.hypot(*(p["m"] - ball)))
        own = sorted([p for p in ps if p["team"] == self.club], key=lambda p: p["d_ball"])
        opp = sorted([p for p in ps if p["team"] == self.opp], key=lambda p: p["d_ball"])
        # direction the club attacks: away from the goal the calibration is measured from
        return {
            "frame": frame, "t": round(frame / self.fps, 2), "ball_m": ball, "players": ps, "own": own, "opp": opp,
            "ball_from_own_goal_m": round(float(ball[0]), 1),
            "own_within_10m": sum(p["d_ball"] < 10 for p in own), "opp_within_10m": sum(p["d_ball"] < 10 for p in opp),
            "own_within_5m": sum(p["d_ball"] < 5 for p in own), "opp_within_5m": sum(p["d_ball"] < 5 for p in opp),
            "opp_ahead_of_ball": sum(p["m"][0] > ball[0] for p in opp), "opp_in_view": len(opp), "own_in_view": len(own),
        }

    # ---- drawing ----
    def base(self, frame_img):
        return cv2.resize(frame_img, (OUT_W, self.OUT_H), interpolation=cv2.INTER_AREA)

    def ring(self, img, xy, colour, r=13, width=3):
        x, y = int(xy[0]), int(xy[1])
        cv2.ellipse(img, (x, y), (r + 2, r // 2 + 2), 0, 0, 360, DARK, width + 2, cv2.LINE_AA)
        cv2.ellipse(img, (x, y), (r, r // 2), 0, 0, 360, colour, width, cv2.LINE_AA)

    def ball_marker(self, img, frame):
        if frame in self.ball:
            x, y = (np.array(self.ball[frame]) * self.S).astype(int)
            cv2.circle(img, (x, y), 9, DARK, 4, cv2.LINE_AA)
            cv2.circle(img, (x, y), 9, YELLOW, 2, cv2.LINE_AA)

    def foot_px(self, p):
        return np.array(p["foot"]) * self.S

    def pitch_circle(self, img, frame, centre, radius, colour, alpha=0.22):
        a = np.linspace(0, 2 * np.pi, 90)
        pts = self.to_image(frame, np.column_stack([centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a)]))
        poly = pts.astype(np.int32)
        layer = img.copy()
        cv2.fillPoly(layer, [poly], colour, cv2.LINE_AA)
        cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, img)
        cv2.polylines(img, [poly], True, colour, 2, cv2.LINE_AA)

    def measured_line(self, img, a, b, colour, label, labels, dashed=False):
        a, b = np.array(a, float), np.array(b, float)
        if dashed:
            n = max(2, int(np.hypot(*(b - a)) / 10))
            for k in range(0, n, 2):
                p, q = a + (b - a) * k / n, a + (b - a) * min(k + 1, n) / n
                cv2.line(img, tuple(p.astype(int)), tuple(q.astype(int)), colour, 2, cv2.LINE_AA)
        else:
            cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), DARK, 4, cv2.LINE_AA)
            cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), colour, 2, cv2.LINE_AA)
        labels.append(((a + b) / 2, label, colour))

    def text(self, img, items):
        """items: (xy, text, size, colour_bgr, boxed). Drawn with PIL for clean type."""
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil, "RGBA")
        for xy, txt, size, colour, boxed in items:
            f = font(size)
            x0, y0, x1, y1 = draw.textbbox((0, 0), txt, font=f)
            x, y = int(xy[0]), int(xy[1])
            if boxed == "centre":
                x, y = x - (x1 - x0) // 2, y - (y1 - y0) // 2
            if boxed:
                draw.rounded_rectangle([x - 6, y - 4 + y0, x + (x1 - x0) + 6, y + y1 + 4], 5, fill=(15, 15, 15, 200))
            draw.text((x, y), txt, font=f, fill=tuple(colour[::-1]))
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    def caption(self, img, txt, tag=None):
        bar = img.copy()
        cv2.rectangle(bar, (0, self.OUT_H - 56), (OUT_W, self.OUT_H), (15, 15, 15), -1)
        cv2.addWeighted(bar, 0.75, img, 0.25, 0, img)
        items = [((24, self.OUT_H - 42), txt, 24, WHITE, False)]
        if tag:
            items.append(((OUT_W - 24 - 11 * len(tag), self.OUT_H - 40), tag, 20, YELLOW, False))
        return self.text(img, items)

    def panel(self, img, title, lines):
        h = 52 + 30 * len(lines)
        layer = img.copy()
        cv2.rectangle(layer, (OUT_W - 430, 20), (OUT_W - 20, 20 + h), (15, 15, 15), -1)
        cv2.addWeighted(layer, 0.8, img, 0.2, 0, img)
        items = [((OUT_W - 410, 32), title, 22, YELLOW, False)]
        items += [((OUT_W - 410, 68 + 30 * k), ln, 19, WHITE, False) for k, ln in enumerate(lines)]
        return self.text(img, items)

    def freeze_squeeze(self, img, m):
        f = m["frame"]
        img = cv2.addWeighted(img, 0.8, np.zeros_like(img), 0.2, 0)
        self.pitch_circle(img, f, m["ball_m"], 10, YELLOW)
        carrier = m["opp"][0]
        # the club's block around the ball: outline of its players within 20 m, measured on the pitch
        block = [p for p in m["own"] if p["d_ball"] < 20]
        pm = np.array([p["m"] for p in block])
        hull = cv2.convexHull(pm.astype(np.float32)).reshape(-1, 2)
        poly = self.to_image(f, hull).astype(np.int32)
        layer = img.copy()
        cv2.fillPoly(layer, [poly], RED, cv2.LINE_AA)
        cv2.addWeighted(layer, 0.18, img, 0.82, 0, img)
        cv2.polylines(img, [poly], True, RED, 2, cv2.LINE_AA)
        depth, width = np.ptp(pm[:, 0]), np.ptp(pm[:, 1])
        dmat = np.hypot(*(pm[:, None, :] - pm[None, :, :]).transpose(2, 0, 1))
        np.fill_diagonal(dmat, np.inf)
        gaps = dmat.min(axis=1)
        self.pitch_circle(img, f, m["ball_m"], 10, YELLOW, alpha=0.12)
        # pressure: the club's three nearest players to the carrier, distance under each
        labels = []
        for p in m["own"][:3]:
            d = float(np.hypot(*(p["m"] - carrier["m"])))
            a, b = self.foot_px(p), self.foot_px(carrier)
            cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), WHITE, 2, cv2.LINE_AA)
            labels.append((a + [0, 26], f"{d:.1f} m", WHITE))
        for p in m["players"]:
            self.ring(img, self.foot_px(p), RED if p["team"] == self.club else BLUE, width=3 if p["d_ball"] < 10 else 2)
        self.ring(img, self.foot_px(carrier), BLUE, r=17, width=3)
        self.ball_marker(img, f)
        img = self.text(img, [(xy, t, 15, c, "centre") for xy, t, c in labels])
        return self.panel(img, "THE SQUEEZE", [
            f"Within 10 m of the ball (yellow): {m['own_within_10m']} v {m['opp_within_10m']}",
            f"Three closest to the carrier: " + ", ".join(
                f"{float(np.hypot(*(p['m'] - carrier['m']))):.1f}" for p in m["own"][:3]) + " m",
            f"Arsenal block (red): {width:.0f} m wide, {depth:.0f} m deep",
            f"Average gap to nearest teammate: {np.mean(gaps):.1f} m",
            f"Ball {m['ball_from_own_goal_m']:.0f} m from Arsenal's goal line",
        ])

    def freeze_won(self, img, m, seconds_to_goal):
        f = m["frame"]
        img = cv2.addWeighted(img, 0.8, np.zeros_like(img), 0.2, 0)
        labels = []
        carrier = m["own"][0]
        nearest_opp = m["opp"][0]
        d_opp = float(np.hypot(*(nearest_opp["m"] - carrier["m"])))
        self.pitch_circle(img, f, carrier["m"], d_opp, (120, 230, 120), alpha=0.18)
        a, b = self.foot_px(carrier), self.foot_px(nearest_opp)
        cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), WHITE, 2, cv2.LINE_AA)
        labels.append(((a + b) / 2 + [0, 22], f"{d_opp:.1f} m", WHITE))
        # direction of attack: 15 m forward from the ball, along the pitch
        a, b = self.to_image(f, [m["ball_m"], m["ball_m"] + [7, 0]])
        cv2.arrowedLine(img, tuple(a.astype(int)), tuple(b.astype(int)), DARK, 7, cv2.LINE_AA, tipLength=0.12)
        cv2.arrowedLine(img, tuple(a.astype(int)), tuple(b.astype(int)), YELLOW, 3, cv2.LINE_AA, tipLength=0.12)
        for p in m["players"]:
            self.ring(img, self.foot_px(p), RED if p["team"] == self.club else BLUE, width=2)
        self.ring(img, self.foot_px(carrier), RED, r=17, width=3)
        self.ball_marker(img, f)
        img = self.text(img, [(xy, t, 16, c, "centre") for xy, t, c in labels])
        return self.panel(img, "BALL WON", [
            f"Won {m['ball_from_own_goal_m']:.0f} m from Arsenal's goal line",
            f"Nearest City player: {d_opp:.1f} m away (green)",
            f"City caught behind the ball: {len(m['opp']) - m['opp_ahead_of_ball']} of {len(m['opp'])} in view",
            f"Goal {seconds_to_goal:.0f} s later",
        ])

    # ---- render ----
    def render(self):
        s = self.spec
        ev = s.get("events", {})
        secs_to_goal = (ev["goal_frame"] - ev["regain_frame"]) / self.fps if ev.get("goal_frame") else float("nan")
        out_path = ROOT / "outputs" / f"breakdown_{self.name}.mp4"
        vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"avc1"), self.fps, (OUT_W, self.OUT_H))
        cap = cv2.VideoCapture(str(self.video))
        pos, cur = -1, None

        def read(i):
            nonlocal pos, cur
            while pos < i:
                ok, cur = cap.read()
                pos += 1
            return self.base(cur)

        title = self.text(np.zeros((self.OUT_H, OUT_W, 3), np.uint8), [
            ((OUT_W // 2, self.OUT_H // 2 - 20), s["title"], 34, WHITE, "centre"),
            ((OUT_W // 2, self.OUT_H // 2 + 30), "Paused at the key moments; distances in metres", 22, YELLOW, "centre")])
        for _ in range(int(2.5 * self.fps)):
            vw.write(title)

        record = {"clip": s["clip"], "calibration_fit_error_m": round(self.fit_error, 2), "moments": []}
        for st in s["script"]:
            if "play" in st:
                a, b = st["play"]
                speed = st.get("speed", 1.0)
                tag = f"{speed:g}x" if speed != 1 else None
                acc = 0.0
                for i in range(a, min(b, len(self.track["frames"]))):
                    img = read(i)
                    self.ball_marker(img, i)
                    img = self.caption(img, st.get("caption", ""), tag)
                    acc += 1 / speed
                    while acc >= 1:
                        vw.write(img)
                        acc -= 1
            else:
                i = st["freeze"]
                m = self.measure(i)
                img = read(i)
                img = self.freeze_squeeze(img, m) if st["kind"] == "squeeze" else self.freeze_won(img, m, secs_to_goal)
                img = self.caption(img, st.get("caption", ""), "PAUSED")
                for _ in range(int(st.get("seconds", 5) * self.fps)):
                    vw.write(img)
                record["moments"].append({k: (round(float(v), 2) if isinstance(v, (float, np.floating)) else v)
                                          for k, v in m.items() if k not in ("players", "own", "opp", "ball_m")}
                                         | {"kind": st["kind"],
                                            "own_nearest_m": [round(p["d_ball"], 1) for p in m["own"][:4]],
                                            "opp_nearest_m": [round(p["d_ball"], 1) for p in m["opp"][:4]]})
        vw.release()
        record["seconds_regain_to_goal"] = round(secs_to_goal, 1)
        (ROOT / "outputs" / f"breakdown_{self.name}.json").write_text(json.dumps(record, indent=2, default=int))
        print("saved", out_path.relative_to(ROOT))
        print(json.dumps(record, indent=2, default=int))


if __name__ == "__main__":
    Breakdown(sys.argv[1]).render()
