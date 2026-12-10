"""Assign tracked people to teams from what they wear.

For every detection, `torso_features` measures two regions of the player's box: the shirt
(upper body, including sleeves) and the shorts. Each region gets
  - a hue histogram of its clearly coloured pixels (36 bins of 10 degrees)
  - the share of white pixels and the share of dark pixels.
A track's features are the mean over its detections.

`classify` then works in two steps:
  1. Candidate team from shirt hue: enough shirt pixels within `window` degrees of a kit's
     hue, and clearly more than for the other kit.
  2. Kit composition check. Each person's colour mix (shirt hue histogram, white and dark
     shares, and the same for the shorts, with grass hues removed) is compared with the
     team's typical mix by histogram intersection: 1 means the same mix, 0 nothing in common.
     Candidates below `min_similarity` are "other". A goalkeeper in dark maroon matches the
     red of Arsenal's shirts but not the red-white-white mix of the whole kit.
     Checked by eye on four clips: outfield players scored 0.71-0.90; goalkeepers,
     stewards, coaching staff, referees and linesmen 0.18-0.57.

People who mostly don't stand on grass (stewards, photographers, staff) are also "other",
as is anyone matching neither kit: referees, coaches, substitutes in bibs, and usually the
goalkeepers.

Colours are OpenCV 8-bit LAB: L in 0-255, a and b centred on 128.
"""
import cv2
import numpy as np
from sklearn.cluster import KMeans

HUE_BINS = 36
REGIONS = {"shirt": (0.15, 0.50), "shorts": (0.50, 0.68)}  # share of box height


# ---------- per-detection features ----------

def _region_features(lab: np.ndarray) -> np.ndarray:
    L, a, b = lab[:, 0], lab[:, 1] - 128, lab[:, 2] - 128
    chroma = np.hypot(a, b)
    hist = np.zeros(HUE_BINS)
    coloured = chroma > 12
    if coloured.any():
        hue = (np.degrees(np.arctan2(b[coloured], a[coloured])) + 360) % 360
        hist = np.bincount((hue // (360 / HUE_BINS)).astype(int), minlength=HUE_BINS)[:HUE_BINS] / len(lab)
    white = ((L > 160) & (chroma < 15)).mean()
    dark = (L < 70).mean()
    return np.concatenate([hist, [white, dark]])


def torso_features(frame: np.ndarray, box) -> dict | None:
    """Shirt and shorts features for one detection, plus the median shirt colour (LAB)."""
    x1, y1, x2, y2 = (int(v) for v in box)
    h, w = y2 - y1, x2 - x1
    if h < 20 or w < 6:
        return None
    xa, xb = max(0, x1 + int(0.15 * w)), x2 - int(0.15 * w)
    out = {}
    for name, (top, bottom) in REGIONS.items():
        crop = frame[max(0, y1 + int(top * h)): y1 + int(bottom * h), xa:xb]
        if crop.size == 0:
            return None
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
        out[name] = _region_features(lab)
        if name == "shirt":
            out["median"] = np.median(lab, axis=0)
    return out


def mean_features(samples: list[dict]) -> dict:
    """Average a track's per-detection features."""
    return {
        "shirt": np.mean([s["shirt"] for s in samples], axis=0).round(4).tolist(),
        "shorts": np.mean([s["shorts"] for s in samples], axis=0).round(4).tolist(),
        "median": np.median([s["median"] for s in samples], axis=0).round(1).tolist(),
    }


def features_from_video(track: dict, video_path: str, per_track: int = 25) -> dict:
    """Recompute track features from a tracked clip's video and stored boxes, without
    re-running detection. Samples up to `per_track` detections per track."""
    dets: dict[str, list] = {}
    for i, f in enumerate(track["frames"]):
        for p in f["players"]:
            dets.setdefault(str(p["id"]), []).append((i, p["box"]))
    wanted: dict[int, list] = {}
    for t, d in dets.items():
        step = max(1, len(d) // per_track)
        for i, box in d[::step][:per_track]:
            wanted.setdefault(i, []).append((t, box))
    samples: dict[str, list] = {}
    cap = cv2.VideoCapture(video_path)
    for i in range(len(track["frames"])):
        ok, frame = cap.read()
        if not ok:
            break
        for t, box in wanted.get(i, []):
            f = torso_features(frame, box)
            if f is not None:
                samples.setdefault(t, []).append(f)
    return {t: mean_features(s) for t, s in samples.items() if len(s) >= 3}


# ---------- colour helpers ----------

def hex_to_rgb(h: str) -> list:
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def hex_to_lab(h: str) -> np.ndarray:
    return cv2.cvtColor(np.uint8([[hex_to_rgb(h)]]), cv2.COLOR_RGB2LAB)[0, 0].astype(float)


def lab_to_rgb(lab) -> list:
    return cv2.cvtColor(np.uint8([[np.clip(lab, 0, 255)]]), cv2.COLOR_LAB2RGB)[0, 0].tolist()


def hue_of(lab) -> float:
    return float((np.degrees(np.arctan2(lab[2] - 128, lab[1] - 128)) + 360) % 360)


def kit_share(hist, hue: float, window: float) -> float:
    """Share of region pixels whose hue is within `window` degrees of `hue`."""
    centres = (np.arange(HUE_BINS) + 0.5) * 360 / HUE_BINS
    diff = np.abs((centres - hue + 180) % 360 - 180)
    return float(np.asarray(hist)[:HUE_BINS][diff <= window].sum())


# ---------- classification ----------

_CENTRES = (np.arange(HUE_BINS) + 0.5) * 360 / HUE_BINS
GRASS_HUES = (_CENTRES > 95) & (_CENTRES < 165)  # pitch green in LAB hue angle


def _region_mix(region) -> np.ndarray:
    r = np.asarray(region, float)
    hist = r[:HUE_BINS].copy()
    hist[GRASS_HUES] = 0
    v = np.concatenate([hist, r[HUE_BINS:HUE_BINS + 2]])  # + white, dark
    return v / v.sum() if v.sum() > 0 else v


def composition(feat: dict) -> np.ndarray:
    """A person's colour mix over shirt and shorts, grass removed; sums to 1."""
    return np.concatenate([_region_mix(feat["shirt"]), _region_mix(feat["shorts"])]) / 2


def classify(track_features: dict, kit_a: str | None = None, kit_b: str | None = None,
             track_on_pitch: dict | None = None, window: float = 35, min_share: float = 0.08,
             margin: float = 2.0, min_on_pitch: float = 0.5,
             min_similarity: float = 0.6) -> tuple[dict, dict]:
    """track_features: {track_id: {"shirt": [...], "shorts": [...], "median": [L, a, b]}}.

    Returns (team_of: {track_id: 'A' | 'B' | 'other'}, display RGB colour for A and B).
    min_similarity: minimum kit-composition similarity to the team's typical player.
    """
    ids = list(track_features)
    team_of = {t: "other" for t in ids}
    if not ids:
        return team_of, {"A": [200, 30, 40], "B": [120, 170, 220]}

    if kit_a and kit_b:
        hue_a, hue_b = hue_of(hex_to_lab(kit_a)), hue_of(hex_to_lab(kit_b))
        for t in ids:
            shirt = track_features[t]["shirt"]
            sa, sb = kit_share(shirt, hue_a, window), kit_share(shirt, hue_b, window)
            if sa >= min_share and sa >= margin * sb:
                team_of[t] = "A"
            elif sb >= min_share and sb >= margin * sa:
                team_of[t] = "B"
        desc = {t: composition(track_features[t]) for t in ids}
        for g in ("A", "B"):
            for _ in range(2):  # second pass: typical mix from accepted members only
                members = [t for t in ids if team_of[t] == g]
                if len(members) < 5:
                    break
                proto = np.median([desc[t] for t in members], axis=0)
                proto /= proto.sum()
                for t in members:
                    if np.minimum(desc[t], proto).sum() < min_similarity:
                        team_of[t] = "other"
    else:
        med_lab = np.array([track_features[t]["median"] for t in ids]) * [0.5, 1, 1]
        k = min(4, len(ids))
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(med_lab)
        big = list(np.argsort(np.bincount(km.labels_, minlength=k))[::-1][:2])
        for t, lab_ in zip(ids, km.labels_):
            team_of[t] = ["A", "B"][big.index(lab_)] if lab_ in big else "other"

    if track_on_pitch:
        for t in ids:
            if track_on_pitch.get(t, 1.0) < min_on_pitch:
                team_of[t] = "other"

    if kit_a and kit_b:  # draw teams in their real kit colours
        return team_of, {"A": hex_to_rgb(kit_a), "B": hex_to_rgb(kit_b)}
    colours = {}
    for g in ("A", "B"):
        members = [track_features[t]["median"] for t in ids if team_of[t] == g]
        colours[g] = lab_to_rgb(np.median(members, axis=0)) if members else [128, 128, 128]
    return team_of, colours
