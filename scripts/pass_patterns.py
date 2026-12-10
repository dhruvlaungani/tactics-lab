"""ML: discover recurring pass 'types' with KMeans on (start, end) coordinates,
then find which ones Arsenal used far more than their opponents (same 38 matches).
Usage: python scripts/pass_patterns.py  -> outputs/pass_patterns.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mplsoccer import Pitch
from sklearn.cluster import KMeans

from tactics import data

OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT.mkdir(exist_ok=True)

K, TOP = 40, 6
m = data.matches("invincibles", "Arsenal")
p = data.passes(m["match_id"])
p = p[p["completed"]]
p["is_ars"] = p["team.name"] == "Arsenal"
X = p[["x", "y", "end_x", "end_y"]].to_numpy()
p["cluster"] = KMeans(n_clusters=K, n_init=10, random_state=0).fit_predict(X)

share = p.groupby("cluster")["is_ars"].agg(ars="sum", n="size")
share["opp"] = share["n"] - share["ars"]
# how much more Arsenal uses this pass type than opponents, normalised by total volume
share["lift"] = (share["ars"] / share["ars"].sum()) / (share["opp"] / share["opp"].sum())
top = share.sort_values("lift", ascending=False).head(TOP)
print(top.round(2))

pitch = Pitch(pitch_type="statsbomb", pitch_color="#22312b", line_color="#c7d5cc")
fig, axs = pitch.grid(nrows=2, ncols=3, figheight=9, title_height=0.06, endnote_height=0, axis=False)
for ax, (c, r) in zip(axs["pitch"].flat, top.iterrows()):
    s = p[(p["cluster"] == c) & p["is_ars"]].sample(min(120, int(r.ars)), random_state=0)
    pitch.arrows(s.x, s.y, s.end_x, s.end_y, width=1.2, headwidth=4, color="#EF0107", alpha=0.45, ax=ax)
    ax.set_title(f"{r.lift:.1f}× opponents' rate · {int(r.ars)} passes", color="white", fontsize=11)
axs["title"].text(0.5, 0.5, "Arsenal 2003/04: pass patterns they used most vs opponents (KMeans, k=40)",
                  ha="center", va="center", color="white", fontsize=15)
fig.set_facecolor("#22312b")
fig.savefig(OUT / "pass_patterns.png", dpi=120, bbox_inches="tight")
print("saved", OUT / "pass_patterns.png")
