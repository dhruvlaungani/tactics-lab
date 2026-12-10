"""Passing network: average player positions + pass-pair volumes."""
import pandas as pd
from mplsoccer import Pitch


def network(p: pd.DataFrame, players: list[str], labels: dict[str, str], min_passes: int = 3):
    """p: one team's passes. players: full names to include (e.g. the regular starters).
    Returns (positions indexed by label, pass pairs between included players)."""
    p = p[p["player.name"].isin(players)].copy()
    p["a"] = p["player.name"].map(labels)
    p["b"] = p["pass.recipient.name"].map(labels)
    pos = p.groupby("a").agg(x=("x", "mean"), y=("y", "mean"), n=("x", "size"))
    done = p[p["completed"] & p["pass.recipient.name"].isin(players)]
    pairs = done.groupby(["a", "b"]).size().reset_index(name="count")
    return pos, pairs[pairs["count"] >= min_passes]


def plot_network(pos, pairs, title, ax=None, color="#EF0107"):
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#22312b", line_color="#c7d5cc")
    if ax is None:
        fig, ax = pitch.draw(figsize=(11, 7.5))
    else:
        pitch.draw(ax=ax)
    mx = pairs["count"].max()
    for _, r in pairs.iterrows():
        a, b = pos.loc[r["a"]], pos.loc[r["b"]]
        pitch.lines(a.x, a.y, b.x, b.y, lw=1 + 9 * r["count"] / mx, color=color,
                    alpha=0.25 + 0.6 * r["count"] / mx, zorder=1, ax=ax)
    pitch.scatter(pos.x, pos.y, s=350 + 900 * pos.n / pos.n.max(), color="white", edgecolors=color, lw=2.5, zorder=2, ax=ax)
    for name, r in pos.iterrows():
        pitch.annotate(name, (r.x, r.y), ha="center", va="center", color="#22312b", fontsize=7, fontweight="bold", zorder=3, ax=ax)
    ax.set_title(title, color="white", fontsize=13)
    ax.figure.set_facecolor("#22312b")
    return ax
