"""Season-level passing measures for one team from StatsBomb open data.

Everything is computed for the team and, as a reference, for their opponents in the same
matches. Pitch: 120 x 80, team attacking towards x = 120, small y = the team's left.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from tactics import data

THIRDS = [(0, 40, "own third"), (40, 80, "middle third"), (80, 120.1, "final third")]
CHANNELS = [(0, 80 / 3, "left"), (80 / 3, 160 / 3, "centre"), (160 / 3, 80.1, "right")]


def _band(v, bands):
    for lo, hi, name in bands:
        if lo <= v < hi:
            return name
    return bands[-1][2]


def zone(x: float, y: float) -> str:
    return f"{_band(x, THIRDS)}, {_band(y, CHANNELS)}"


def describe(sx, sy, ex, ey) -> str:
    """Plain description of a pass from its (average) start and end points."""
    length = np.hypot(ex - sx, ey - sy) * 0.9  # one StatsBomb unit is roughly 0.9 m
    size = "short" if length < 15 else "medium" if length < 30 else "long"
    direction = "forward" if ex - sx > 5 else "backward" if sx - ex > 5 else "sideways"
    a, b = zone(sx, sy), zone(ex, ey)
    where = f"within {a}" if a == b else f"from {a} to {b}"
    return f"{size} {direction} passes {where}"


def season_passes(team: str, competition_id: int, season_id: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(matches, all passes in those matches with an is_team column)."""
    m = data.matches(competition_id, season_id, team)
    p = data.passes(m["match_id"])
    p = p.assign(is_team=p["team.name"] == team)
    return m, p


def summary(m: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    """Per-match passing measures for the team and their opponents."""
    rows = {}
    for side, sub in (("team", p[p.is_team]), ("opponents", p[~p.is_team])):
        n = len(m)
        done = sub[sub.completed]
        final = sub[sub.end_x >= 80]
        rows[side] = {
            "passes per match": len(sub) / n,
            "completion %": 100 * sub.completed.mean(),
            "passes ending in final third per match": len(final) / n,
            "share of passes ending in final third %": 100 * len(final) / len(sub),
            "long passes (>30 m) %": 100 * (np.hypot(sub.end_x - sub.x, sub.end_y - sub.y) * 0.9 > 30).mean(),
            "of those, ending on the left %": 100 * (final.end_y < 80 / 3).mean(),
            "of those, ending in the centre %": 100 * final.end_y.between(80 / 3, 160 / 3).mean(),
            "of those, ending on the right %": 100 * (final.end_y > 160 / 3).mean(),
            "completed passes per match": len(done) / n,
        }
    return pd.DataFrame(rows)


def top_pairs(p: pd.DataFrame, labels: dict, n: int = 8) -> pd.DataFrame:
    done = p[p.is_team & p.completed & p["pass.recipient.name"].notna()]
    pairs = done.groupby(["player.name", "pass.recipient.name"]).size().sort_values(ascending=False).head(n)
    return pd.DataFrame([{"from": labels.get(a, a), "to": labels.get(b, b), "completed passes": c}
                         for (a, b), c in pairs.items()])


def pass_types(p: pd.DataFrame, k: int = 40, seed: int = 0) -> pd.DataFrame:
    """KMeans on start/end points of all completed passes (team and opponents together).

    lift = the cluster's share of the team's passes / its share of the opponents' passes:
    above 1, the team used this kind of pass more than their opponents did.
    """
    p = p[p.completed].copy()
    X = p[["x", "y", "end_x", "end_y"]].to_numpy()
    p["cluster"] = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
    g = p.groupby("cluster")
    out = g.agg(team=("is_team", "sum"), total=("is_team", "size"),
                x=("x", "mean"), y=("y", "mean"), end_x=("end_x", "mean"), end_y=("end_y", "mean"))
    out["opponents"] = out["total"] - out["team"]
    out["lift"] = (out["team"] / out["team"].sum()) / (out["opponents"] / out["opponents"].sum())
    out["description"] = [describe(r.x, r.y, r.end_x, r.end_y) for r in out.itertuples()]
    out.attrs["passes"] = p
    return out.sort_values("lift", ascending=False)
