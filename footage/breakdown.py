"""Annotated breakdown of one passage of play: slow motion, pauses, and measurements in metres.

Usage: python footage/breakdown.py breakdowns/<name>.yaml
  -> outputs/breakdown_<name>.mp4   (video, not committed)
  -> outputs/breakdown_<name>.json  (the measurements shown in the video)

The YAML lists the clip, a pitch calibration in one frame, ball positions marked by eye
where the detector missed the ball, where to zoom, and a script of play / freeze steps
(see breakdowns/ars_mci_0058_press.yaml). Slow motion is smoothed by generating
in-between frames from optical flow.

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
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT_W = 1280
FONT_PATHS = ["/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
RED, BLUE, YELLOW, WHITE, DARK, GREEN = (46, 16, 200), (233, 197, 152), (60, 220, 255), (255, 255, 255), (25, 25, 25), (110, 225, 110)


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
        # calibration x is metres from one goal line: the club's own goal ("own", the club attacks
        # towards larger x) or the goal the club attacks ("opponent", towards smaller x)
        self.sign = 1 if s["calibration"].get("from", "own") == "own" else -1
        self.goal_label = s["calibration"].get("goal_label", "the goal line")
        self.fit_error = float(np.abs(cv2.perspectiveTransform(cal[:, None, :2], self.H_cal)[:, 0] - cal[:, 2:]).max())
        self._camera()

    # ---- geometry ----
    def _camera(self):
        """Homography image -> pitch for every frame between the first freeze and the calibration frame."""
        freezes = [st["freeze"] for st in self.spec["script"] if st.get("kind") in ("squeeze", "won")]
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
        self.homog = {self.cal_frame: self.H_cal}
        to_cal = np.eye(3)
        for i in range(self.cal_frame, lo, -1):          # frames before the calibration frame
            to_cal = to_cal @ steps[i]
            self.homog[i - 1] = self.H_cal @ to_cal
        to_cal = np.eye(3)
        for i in range(self.cal_frame + 1, hi + 1):       # frames after it
            to_cal = to_cal @ np.linalg.inv(steps[i])
            self.homog[i] = self.H_cal @ to_cal

    def to_pitch(self, frame, pts):
        return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), self.homog[frame]).reshape(-1, 2)

    def to_image(self, frame, pts):
        """Pitch metres -> source-video pixels."""
        return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), np.linalg.inv(self.homog[frame])).reshape(-1, 2)

    def players(self, frame):
        exact = self._exact_feet(frame)
        out = []
        for p in self.track["frames"][frame]["players"]:
            team = self.team_of.get(str(p["id"]))
            if team in ("A", "B"):
                out.append({"id": p["id"], "team": team, "foot": exact.get(p["id"], p["foot"])})
        return out

    def _exact_feet(self, frame):
        """Fresh detections for a paused frame, matched to track IDs by box overlap.

        The tracker's boxes are smoothed over time and can trail a sprinting player by a
        few pixels, which shows when a pause is zoomed in."""
        if not hasattr(self, "_feet"):
            self._feet = {}
        if frame in self._feet:
            return self._feet[frame]
        from ultralytics import YOLO
        if not hasattr(self, "_model"):
            self._model = YOLO(str(ROOT / "models" / "yolo11m.pt"))
        cap = cv2.VideoCapture(str(self.video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, img = cap.read()
        det = self._model.predict(img, classes=[0], conf=0.2, imgsz=1280, verbose=False)[0].boxes.xyxy.cpu().numpy()

        def iou(a, b):
            ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
            inter = ix * iy
            return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)

        feet = {}
        for p in self.track["frames"][frame]["players"]:
            if len(det) == 0:
                break
            scores = [iou(p["box"], d) for d in det]
            k = int(np.argmax(scores))
            if scores[k] > 0.3:
                x1, y1, x2, y2 = det[k]
                feet[p["id"]] = [float((x1 + x2) / 2), float(y2)]
        self._feet[frame] = feet
        return feet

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
            "ball_from_goal_m": round(float(ball[0]), 1),
            "own_within_10m": sum(p["d_ball"] < 10 for p in own), "opp_within_10m": sum(p["d_ball"] < 10 for p in opp),
            "own_within_5m": sum(p["d_ball"] < 5 for p in own), "opp_within_5m": sum(p["d_ball"] < 5 for p in opp),
            "opp_ahead_of_ball": sum((p["m"][0] - ball[0]) * self.sign > 0 for p in opp), "opp_in_view": len(opp), "own_in_view": len(own),
        }

    # ---- view: zoom and pan ----
    def set_view(self, frame, z):
        """Crop window for source frame `frame` at zoom z (1 = whole frame), centred on the zoom keyframes."""
        zs = self.spec.get("zoom", {})
        keys = sorted((int(k), v) for k, v in (zs.get("centre") or {}).items())
        full = np.array([self.W / 2, self.H / 2])
        if keys and z > 1:
            ks = [k for k, _ in keys]
            target = np.array([np.interp(frame, ks, [v[0] for _, v in keys]), np.interp(frame, ks, [v[1] for _, v in keys])])
            progress = (z - 1) / max(zs.get("factor", 1.6) - 1, 1e-6)
            c = full + (target - full) * min(progress, 1)
        else:
            c = full
        w, h = self.W / z, self.H / z
        x0 = float(np.clip(c[0] - w / 2, 0, self.W - w))
        y0 = float(np.clip(c[1] - h / 2, 0, self.H - h))
        self.view = (x0, y0, OUT_W / w, w, h)

    def px(self, src):
        x0, y0, k, _, _ = self.view
        return (np.asarray(src, float) - [x0, y0]) * k

    def crop(self, frame_img):
        x0, y0, _, w, h = self.view
        c = frame_img[int(y0):int(y0 + h), int(x0):int(x0 + w)]
        return cv2.resize(c, (OUT_W, self.OUT_H), interpolation=cv2.INTER_AREA if w > OUT_W else cv2.INTER_CUBIC)

    # ---- smooth slow motion ----
    def tween(self, a, b, t):
        """Frame between a and b at fraction t, by warping both along the optical flow."""
        ga, gb = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (a, b))
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        fab, fba = dis.calc(ga, gb, None), dis.calc(gb, ga, None)
        h, w = ga.shape
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        wa = cv2.remap(a, gx - t * fab[..., 0], gy - t * fab[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        wb = cv2.remap(b, gx - (1 - t) * fba[..., 0], gy - (1 - t) * fba[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.addWeighted(wa, 1 - t, wb, t, 0)


    # ---- render ----
    def render(self):
        s = self.spec
        ev = s.get("events", {})
        regain, goal = ev.get("regain_frame"), ev.get("goal_frame")
        self.secs_to_goal = (goal - regain) / self.fps if goal and regain else float("nan")
        factor = s.get("zoom", {}).get("factor", 1.6)
        out_path = ROOT / "outputs" / f"breakdown_{self.name}.mp4"
        vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"avc1"), self.fps, (OUT_W, self.OUT_H))
        cap = cv2.VideoCapture(str(self.video))
        frames, read_to = {}, [-1]

        def raw(i):
            while read_to[0] < i:
                ok, img = cap.read()
                if not ok:
                    raise IndexError(i)
                read_to[0] += 1
                frames[read_to[0]] = img
                frames.pop(read_to[0] - 3, None)  # keep only the last few frames in memory
            return frames[i]

        z = 1.0
        n_chapters = sum("chapter" in st for st in s["script"] if "play" in st)
        chapter, chapter_no = None, 0
        record = {"clip": s["clip"], "calibration_fit_error_m": round(self.fit_error, 2), "moments": []}
        for st in s["script"]:
            target = factor if st.get("zoom") else 1.0
            if "play" in st:
                if st.get("chapter"):
                    chapter, chapter_no = st["chapter"], chapter_no + 1
                a, b = st["play"]
                speed = st.get("speed", 1.0)
                for k in range(int(round((b - a) / speed))):
                    t_src = a + k * speed
                    i, frac = int(t_src), t_src - int(t_src)
                    z += (target - z) * 0.12
                    self.set_view(i, z)
                    img = self.crop(raw(i))
                    if frac > 0.05 and i + 1 < len(self.track["frames"]):
                        img = self.tween(img, self.crop(raw(i + 1)), frac)
                    clock = (t_src - regain) / self.fps if st.get("clock") and regain else None
                    vw.write(self.playback_overlay(img, chapter, chapter_no, n_chapters,
                                                   f"{speed:g}× speed" if speed != 1 else None, clock))
            else:
                i, kind = st["freeze"], st["kind"]
                self.set_view(i, z)
                still = Still(self, i, self.crop(raw(i)), kind, (chapter, chapter_no, n_chapters))
                total = int(st.get("seconds", 5) * self.fps)
                last = None
                for k in range(total):
                    t = k / self.fps
                    if t <= still.duration + 0.05 or last is None:
                        last = still.render(t)
                    vw.write(last)
                if still.m is not None:
                    m = still.m
                    record["moments"].append({k: (round(float(v), 2) if isinstance(v, (float, np.floating)) else v)
                                              for k, v in m.items() if k not in ("players", "own", "opp", "ball_m")}
                                             | {"kind": kind,
                                                "own_nearest_m": [round(p["d_ball"], 1) for p in m["own"][:4]],
                                                "opp_nearest_m": [round(p["d_ball"], 1) for p in m["opp"][:4]]})
        vw.release()
        record["seconds_regain_to_goal"] = round(self.secs_to_goal, 1)
        (ROOT / "outputs" / f"breakdown_{self.name}.json").write_text(json.dumps(record, indent=2, default=int))
        print("saved", out_path.relative_to(ROOT))

    def playback_overlay(self, img, chapter, no, total, speed_note, clock):
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(pil, "RGBA")
        chapter_tag(dr, self.spec.get("subtitle", ""), chapter, no, total, speed_note, self.OUT_H)
        if clock is not None and clock >= 0:
            big = f"+{clock:.1f} s"
            w = dr.textlength(big, font=din(46))
            x = OUT_W // 2 - (w + 40) // 2
            dr.rounded_rectangle((x, 26, x + w + 40, 98), 14, fill=(10, 12, 16, 170))
            dr.text((x + 20, 34), big, font=din(46), fill=ARS_RED)
            note = "SINCE WINNING THE BALL"
            dr.text((OUT_W // 2 - dr.textlength(note, font=av(12, 2)) // 2, 104), note, font=av(12, 2),
                    fill=(255, 255, 255, 210))
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# ---- look ----
DIN = "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf"
AVENIR = "/System/Library/Fonts/Avenir Next.ttc"
ARS_RED = (239, 40, 46, 255)
CITY_SKY = (150, 197, 233, 235)
# BGR floats for drawing on the pitch
F_RED, F_SKY, F_WHITE = np.array([0.18, 0.12, 0.92]), np.array([0.95, 0.80, 0.45]), np.array([1.0, 1.0, 1.0])


def din(size):
    return ImageFont.truetype(DIN, size) if Path(DIN).exists() else font(size)


def av(size, style=2):
    """Avenir Next: style 0 bold, 2 demi bold, 5 medium."""
    return ImageFont.truetype(AVENIR, size, index=style) if Path(AVENIR).exists() else font(size)


def ease(p):
    p = min(max(p, 0.0), 1.0)
    return 1 - (1 - p) ** 3


def chapter_tag(dr, subtitle, chapter, no, total, speed_note=None, height=720):
    """Chapter name bottom-left, clear of the broadcaster's scoreboard."""
    if not chapter:
        return
    head = f"{chapter.upper()}  ·  {no} / {total}"
    y = height - 74
    w = max(dr.textlength(head, font=av(17, 2)), dr.textlength(subtitle.upper(), font=av(13, 5)))
    extra = dr.textlength(speed_note, font=av(13, 0)) + 34 if speed_note else 0
    dr.rounded_rectangle((28, y - 10, 28 + w + extra + 26, y + 46), 12, fill=(10, 12, 16, 150))
    dr.rectangle((28, y + 2, 32, y + 34), fill=ARS_RED)
    dr.text((44, y - 2), head, font=av(17, 2), fill=(255, 255, 255, 240))
    dr.text((44, y + 20), subtitle.upper(), font=av(13, 5), fill=(255, 255, 255, 150))
    if speed_note:
        x = 44 + dr.textlength(head, font=av(17, 2)) + 14
        dr.rounded_rectangle((x, y - 2, x + dr.textlength(speed_note, font=av(13, 0)) + 18, y + 20), 11, fill=(255, 255, 255, 45))
        dr.text((x + 9, y + 1), speed_note, font=av(13, 0), fill=(255, 255, 255, 235))


class Still:
    """One paused frame: players cut out, pitch graded, graphics painted on the grass under
    the players, and a stat card. render(t) gives the frame t seconds into the pause, so the
    graphics build up one after another."""

    SEG_MODEL = None

    def __init__(self, bd, frame, img_u8, kind, chapter):
        self.bd, self.f, self.kind, self.chapter = bd, frame, kind, chapter
        self.img = img_u8.astype(np.float32) / 255
        self.H, self.W = self.img.shape[:2]
        self.m = bd.measure(frame) if kind in ("squeeze", "won") else None
        self._cut_out(img_u8)
        self.duration = {"squeeze": 1.6, "won": 1.9, "goal": 0.8}[kind]

    # -- pixels --
    def _cut_out(self, img_u8):
        from ultralytics import YOLO
        if Still.SEG_MODEL is None:
            Still.SEG_MODEL = YOLO(str(ROOT / "models" / "yolo11m-seg.pt"))
        seg = Still.SEG_MODEL.predict(img_u8, classes=[0], conf=0.2, imgsz=1280, retina_masks=True, verbose=False)[0]
        people = np.zeros((self.H, self.W), np.float32)
        if seg.masks is not None:
            people = np.clip(seg.masks.data.cpu().numpy().sum(0), 0, 1)[:self.H, :self.W].astype(np.float32)
        people = cv2.erode((people > 0.5).astype(np.float32), np.ones((3, 3), np.uint8))
        self.people = cv2.GaussianBlur(people, (3, 3), 0)[..., None]
        hue = cv2.cvtColor(self.img, cv2.COLOR_BGR2HSV)[..., 0]
        keep = self.people * (1 - ((hue > 60) & (hue < 160)).astype(np.float32)[..., None])
        hsv = cv2.cvtColor(self.img, cv2.COLOR_BGR2HSV)
        hsv[..., 1] *= 0.55
        hsv[..., 2] *= 0.62
        self.graded = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR) * (1 - keep) + self.img * keep

    def poly(self, pts_m):
        return self.bd.px(self.bd.to_image(self.f, pts_m)).astype(np.int32)

    def circle_m(self, centre, r, n=120):
        a = np.linspace(0, 2 * np.pi, n)
        return self.poly(np.column_stack([centre[0] + r * np.cos(a), centre[1] + r * np.sin(a)]))

    # -- ground layer helpers (col: HxWx3, a: HxW) --
    @staticmethod
    def stamp(col, a, colour, mask, k=1.0):
        mk = (mask * k)[..., None]
        col[:] = col * (1 - mk) + colour * mk
        a[:] = np.maximum(a, mask * k)

    def mask(self):
        return np.zeros((self.H, self.W), np.float32)

    def player_disc(self, col, a, p, colour, p_anim, r=1.1):
        if p_anim <= 0:
            return
        rr = r * (0.4 + 0.6 * ease(p_anim))
        d, rg = self.mask(), self.mask()
        cv2.fillPoly(d, [self.circle_m(p["m"], rr)], 1.0, cv2.LINE_AA)
        cv2.polylines(rg, [self.circle_m(p["m"], rr)], True, 1.0, 2, cv2.LINE_AA)
        self.stamp(col, a, colour, np.clip(d * 0.35 + rg, 0, 1), ease(p_anim))

    def soft_disc(self, col, a, centre, r, colour, p_anim, inner=0.22, ring=0.9):
        if p_anim <= 0:
            return
        rr = r * ease(p_anim)
        d = self.mask()
        for q in np.linspace(rr, 0.3, 14):
            cv2.fillPoly(d, [self.circle_m(centre, q)], 0.05 + inner * (1 - q / max(rr, 1e-6)) ** 0.5)
        rg = self.mask()
        cv2.polylines(rg, [self.circle_m(centre, rr)], True, 1.0, 2, cv2.LINE_AA)
        self.stamp(col, a, colour, np.clip(d + rg * ring, 0, 1), min(1, p_anim * 2))

    def ground_line(self, col, a, p0, p1, colour, p_anim, width=3, glow=True):
        if p_anim <= 0:
            return
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        end = p0 + (p1 - p0) * ease(p_anim)
        ln = self.mask()
        cv2.polylines(ln, [self.poly([p0, end])], False, 1.0, width, cv2.LINE_AA)
        if glow:
            ln = np.clip(ln + cv2.GaussianBlur(ln, (0, 0), 5) * 1.2, 0, 1)
        self.stamp(col, a, colour, ln, 0.9)

    def compose(self, grade, col, a):
        base = self.img * (1 - grade) + self.graded * grade
        g = cv2.GaussianBlur(col * a[..., None], (0, 0), 4) * 0.35
        ga = np.clip(a + cv2.GaussianBlur(a, (0, 0), 4) * 0.35, 0, 1)[..., None] * (1 - self.people)
        out = base * (1 - ga) + np.clip(col + g, 0, 1) * ga
        return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8)[..., ::-1])

    # -- type --
    def card(self, pil, p_anim, kicker, big, lines, detail, big_colour=ARS_RED):
        if p_anim <= 0:
            return
        e = ease(p_anim)
        dy = int((1 - e) * 40)
        x0, y1 = 36, self.H - 36 + dy
        dr0 = ImageDraw.Draw(pil)
        bw = dr0.textlength(big, font=din(84))
        lw = max(dr0.textlength(l.upper(), font=av(22, 0)) for l in lines)
        dw = dr0.textlength(detail, font=av(17, 5)) if detail else 0
        x1 = int(x0 + 30 + max(bw + 24 + lw, dw) + 34)
        y0 = y1 - (160 if detail else 128)
        box = (x0, y0, x1, y1)
        blur = pil.crop(box).filter(ImageFilter.GaussianBlur(14))
        layer = Image.new("RGBA", pil.size, (0, 0, 0, 0))
        layer.paste(blur, box[:2])
        dr = ImageDraw.Draw(layer, "RGBA")
        dr.rounded_rectangle(box, 14, fill=(10, 12, 16, 205))
        dr.rectangle((x0, y0 + 18, x0 + 5, y1 - 18), fill=ARS_RED)
        dr.text((x0 + 30, y0 + 14), kicker.upper(), font=av(17, 2), fill=(255, 255, 255, 170))
        dr.text((x0 + 28, y0 + 34), big, font=din(84), fill=big_colour)
        for k, line in enumerate(lines):
            dr.text((x0 + 30 + bw + 24, y0 + 58 + 26 * k), line.upper(), font=av(22, 0), fill=(255, 255, 255, 255))
        if detail:
            dr.text((x0 + 30, y0 + 126), detail, font=av(17, 5), fill=(255, 255, 255, 200))
        alpha = layer.getchannel("A").point(lambda v: int(v * e))
        layer.putalpha(alpha)
        pil.alpha_composite(layer) if pil.mode == "RGBA" else pil.paste(layer, (0, 0), layer)

    def tag(self, pil, foot, text, bg, fg, p_anim, lift=110, size=15):
        if p_anim <= 0:
            return
        e = ease(p_anim)
        layer = Image.new("RGBA", pil.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(layer, "RGBA")
        cx, cy = self.bd.px(foot)
        sc = self.bd.view[2] / self.bd.S
        top = cy - lift * sc / 1.5 - (1 - e) * 12
        tw = dr.textlength(text, font=av(size, 0))
        dr.rounded_rectangle((cx - tw / 2 - 10, top - 4, cx + tw / 2 + 10, top + size + 7), (size + 11) // 2, fill=bg)
        dr.text((cx - tw / 2, top - 1), text, font=av(size, 0), fill=fg)
        dr.line((cx, top + size + 7, cx, cy - 70 * sc / 1.5), fill=(255, 255, 255, 160), width=2)
        layer.putalpha(layer.getchannel("A").point(lambda v: int(v * e)))
        pil.paste(layer, (0, 0), layer)

    def mid_tag(self, pil, xy, text, p_anim):
        if p_anim <= 0:
            return
        e = ease(p_anim)
        layer = Image.new("RGBA", pil.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(layer, "RGBA")
        tw = dr.textlength(text, font=av(15, 0))
        x, y = xy
        dr.rounded_rectangle((x - tw / 2 - 9, y - 12, x + tw / 2 + 9, y + 12), 12, fill=(10, 12, 16, 210))
        dr.text((x - tw / 2, y - 10), text, font=av(15, 0), fill=(255, 255, 255, 255))
        layer.putalpha(layer.getchannel("A").point(lambda v: int(v * e)))
        pil.paste(layer, (0, 0), layer)

    def finish(self, pil):
        return cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)

    # -- the pauses --
    def render(self, t):
        return getattr(self, f"_{self.kind}")(t)

    def _squeeze(self, t):
        m, bd = self.m, self.bd
        carrier = m["opp"][0]
        pressers = m["own"][:2]
        col, a = np.zeros((self.H, self.W, 3), np.float32), self.mask()
        self.soft_disc(col, a, m["ball_m"], 10, F_WHITE, (t - 0.2) / 0.5, inner=0.12, ring=0.55)
        for p in m["players"]:
            if p["d_ball"] < 10:
                self.player_disc(col, a, p, F_RED if p["team"] == bd.club else F_SKY, (t - 0.45) / 0.35,
                                 r=1.5 if p is carrier else 1.1)
        for k, p in enumerate(pressers):
            self.ground_line(col, a, p["m"], carrier["m"], F_WHITE, (t - 0.8 - 0.15 * k) / 0.35, width=3)
        pil = self.compose(ease(t / 0.3), col, a)
        self.tag(pil, carrier["foot"], "ON THE BALL", CITY_SKY, (10, 20, 35, 255), (t - 0.6) / 0.3)
        for k, p in enumerate(pressers):
            d = float(np.hypot(*(p["m"] - carrier["m"])))
            mid = (bd.px(p["foot"]) + bd.px(carrier["foot"])) / 2 + [0, 26]
            self.mid_tag(pil, mid + [0, 30 * k], f"{d:.1f} m", (t - 1.1 - 0.15 * k) / 0.3)
        d1 = float(np.hypot(*(pressers[0]["m"] - carrier["m"])))
        self.card(pil, (t - 0.7) / 0.4, "The press", f"{d1:.1f} m",
                  ["Nearest Arsenal player", "to City's man on the ball"],
                  f"{m['own_within_10m']} v {m['opp_within_10m']} within 10 m  ·  "
                  f"{m['ball_from_goal_m']:.0f} m from {bd.goal_label.replace(' line', '')}")
        return self.finish(pil)

    def _won(self, t):
        m, bd = self.m, self.bd
        carrier = m["own"][0]
        bx = m["ball_m"][0]
        ahead = [p for p in m["opp"] if (p["m"][0] - bx) * bd.sign > 0]
        d_opp = float(np.hypot(*(m["opp"][0]["m"] - carrier["m"])))
        col, a = np.zeros((self.H, self.W, 3), np.float32), self.mask()
        # open pitch between the ball and the goal being attacked
        p_zone = ease((t - 0.5) / 0.4)
        if p_zone > 0:
            zone = self.mask()
            goal_x = 0.0 if bd.sign < 0 else 105.0
            for k in range(24):
                x0, x1 = bx + (goal_x - bx) * k / 24, bx + (goal_x - bx) * (k + 1) / 24
                cv2.fillPoly(zone, [self.poly([[x0, -34], [x0, 34], [x1, 34], [x1, -34]])], 0.16 * (1 - k / 24) ** 1.6)
            self.stamp(col, a, F_RED, zone, p_zone)
        self.ground_line(col, a, [bx, -34], [bx, 34], F_WHITE, (t - 0.2) / 0.5)
        for p in m["players"]:
            self.player_disc(col, a, p, F_RED if p["team"] == bd.club else F_SKY, (t - 0.6) / 0.35,
                             r=1.5 if p is carrier else 1.1)
        self.soft_disc(col, a, carrier["m"], d_opp, F_WHITE, (t - 0.9) / 0.4)
        y = carrier["m"][1]
        for k in range(3):
            pk = ease((t - 1.15 - 0.12 * k) / 0.25)
            if pk > 0:
                cx = bx + (3.0 + 2.2 * k) * bd.sign
                s_ = bd.sign
                chev = self.mask()
                cv2.fillPoly(chev, [self.poly([[cx, y - 1.6], [cx + 1.2 * s_, y], [cx, y + 1.6],
                                               [cx - 0.6 * s_, y + 1.6], [cx + 0.6 * s_, y], [cx - 0.6 * s_, y - 1.6]])],
                             1.0, cv2.LINE_AA)
                self.stamp(col, a, F_RED * 1.1, chev, pk * (0.95 - 0.25 * k))
        pil = self.compose(ease(t / 0.3), col, a)
        self.tag(pil, carrier["foot"], "WINS IT", ARS_RED, (255, 255, 255, 255), (t - 0.8) / 0.3)
        for p in ahead:
            self.tag(pil, p["foot"], "ONLY CITY PLAYER GOAL-SIDE" if len(ahead) == 1 else "GOAL-SIDE",
                     CITY_SKY, (10, 20, 35, 255), (t - 1.3) / 0.3, size=13)
        behind = len(m["opp"]) - len(ahead)
        self.card(pil, (t - 0.7) / 0.4, "Ball won", f"{behind}/{len(m['opp'])}",
                  ["City players", "caught behind the ball"],
                  f"{m['ball_from_goal_m']:.0f} m from goal  ·  {d_opp:.1f} m of space  ·  "
                  f"goal in {bd.secs_to_goal:.1f} s")
        return self.finish(pil)

    def _goal(self, t):
        col, a = np.zeros((self.H, self.W, 3), np.float32), self.mask()
        pil = self.compose(0.6 * ease(t / 0.3), col, a)
        ev = self.bd.spec.get("events", {})
        self.card(pil, (t - 0.2) / 0.4, "Goal", f"{self.bd.secs_to_goal:.1f} s",
                  ["From winning the ball", "to the ball in the net"], ev.get("goal_note", ""))
        return self.finish(pil)


if __name__ == "__main__":
    Breakdown(sys.argv[1]).render()
