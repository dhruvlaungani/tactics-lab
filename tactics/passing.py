"""Passing network: average player positions + pass-pair volumes."""
import matplotlib.pyplot as plt
import pandas as pd
from mplsoccer import Pitch


def network(p: pd.DataFrame, min_passes: int = 3):
    """p = passes for one team (one or many matches), starting XI only ideally."""
    p = p.copy()
    done = p[p["completed"] & p["pass.recipient.name"].notna()]
    short = lambda n: n.split()[-1]
    pos = p.groupby("player.name").agg(x=("x", "mean"), y=("y", "mean"), n=("x", "size"))
    pos.index = pos.index.map(short)
    pairs = (
        done.assign(a=done["player.name"].map(short), b=done["pass.recipient.name"].map(short))
        .groupby(["a", "b"]).size().reset_index(name="count")
    )
    pairs = pairs[(pairs["count"] >= min_passes) & pairs["a"].isin(pos.index) & pairs["b"].isin(pos.index)]
    return pos, pairs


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
    pitch.scatter(pos.x, pos.y, s=250 + 900 * pos.n / pos.n.max(), color="white", edgecolors=color, lw=2.5, zorder=2, ax=ax)
    for name, r in pos.iterrows():
        pitch.annotate(name, (r.x, r.y), ha="center", va="center", color="#22312b", fontsize=8, fontweight="bold", zorder=3, ax=ax)
    ax.set_title(title, color="white", fontsize=13)
    ax.figure.set_facecolor("#22312b")
    return ax
