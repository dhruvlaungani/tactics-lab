"""Team-shape measures from tracked broadcast footage (screen coordinates).

Without a pitch calibration, on-screen distances depend on zoom and camera angle.
Both teams share the same camera in any one frame, so the measures here are
ratios between the two teams within a frame, which cancel zoom out.
Perspective still compresses distances in depth, so treat values as relative,
not as metres.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_track(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def spread(points: np.ndarray) -> float:
    """Root-mean-square distance of players from their team's centre."""
    return float(np.sqrt(((points - points.mean(axis=0)) ** 2).sum(axis=1).mean()))


def frame_table(track: dict, min_players: int = 6, ball_radius: float = 0.05,
                smooth_s: float = 1.0, max_player_height: float = 0.15) -> pd.DataFrame:
    """One row per frame: spread of each team (a = home, b = away), their ratio a/b, and which
    team is nearest the ball.

    Possession is approximated by the team of the player nearest the ball (within
    ball_radius x frame width), smoothed with a rolling majority over smooth_s seconds.
    Frames where either team has fewer than min_players or more than 10 visible are dropped, and so are
    close-ups and replays, detected as frames where the median player is taller than
    max_player_height x frame height (in wide shots players are well under 10%).
    """
    W = track["width"]
    rows = []
    for i, f in enumerate(track["frames"]):
        pts = {"a": [], "b": []}
        for p in f["players"]:
            team = {"A": "a", "B": "b"}.get(track["team_of"].get(str(p["id"]), ""))
            if team:
                pts[team].append(p["foot"])
        near = None
        if f["ball"]:
            best = None
            for team, ps in pts.items():
                for x, y in ps:
                    d = np.hypot(x - f["ball"][0], y - f["ball"][1])
                    if best is None or d < best:
                        best, near = d, team
            if best is None or best > ball_radius * W:
                near = None
        rows.append({
            "frame": i, "t": f["t"], "n_a": len(pts["a"]), "n_b": len(pts["b"]),
            "spread_a": spread(np.array(pts["a"])) / W if len(pts["a"]) >= 2 else np.nan,
            "spread_b": spread(np.array(pts["b"])) / W if len(pts["b"]) >= 2 else np.nan,
            "near_ball": near,
            "player_h": float(np.median([p["box"][3] - p["box"][1] for p in f["players"]])) / track["height"]
            if f["players"] else np.nan,
        })
    df = pd.DataFrame(rows)
    # rolling majority of nearest-team over smooth_s seconds (unknown frames don't vote)
    win = max(1, int(round(smooth_s * track["fps"])))
    code = df["near_ball"].map({"a": 1.0, "b": -1.0})
    vote = code.rolling(win, center=True, min_periods=1).mean()
    df["possession"] = np.where(vote > 0.2, "a", np.where(vote < -0.2, "b", "unclear"))
    df["ratio"] = df["spread_a"] / df["spread_b"]
    wide = df["player_h"] <= max_player_height
    # more than 10 outfield players for a team means someone is mislabelled: skip the frame
    plausible = (df["n_a"] <= 10) & (df["n_b"] <= 10)
    return df[wide & plausible & (df["n_a"] >= min_players) & (df["n_b"] >= min_players)].reset_index(drop=True)


def clip_summary(track: dict, focus: str = "a", min_phase_s: float = 2.0) -> dict:
    """Shape measures for one clip from one team's point of view (focus 'a' = home, 'b' = away).

    ratio_*: focus team's spread / opponent's spread in the same frame (< 1: focus more compact).
    A phase (focus team on the ball / opponent on the ball) needs min_phase_s seconds of
    frames to get a ratio; otherwise it is NaN.
    """
    df = frame_table(track)
    other = "b" if focus == "a" else "a"
    ratio = df["ratio"] if focus == "a" else 1 / df["ratio"]
    own, opp = df["possession"] == focus, df["possession"] == other
    need = min_phase_s * track["fps"]
    return {
        "frames_used": len(df), "frames_total": len(track["frames"]),
        "seconds_used": round(len(df) / track["fps"], 1),
        "share_own_ball": round(own.mean(), 2) if len(df) else np.nan,
        "share_opp_ball": round(opp.mean(), 2) if len(df) else np.nan,
        "ratio_all": ratio.median() if len(df) else np.nan,
        "ratio_own_ball": ratio[own].median() if own.sum() >= need else np.nan,
        "ratio_opp_ball": ratio[opp].median() if opp.sum() >= need else np.nan,
    }
