"""Compare how spread out each team is, with and without the ball, across tracked clips.

Usage: python scripts/footage_shape.py
  -> outputs/footage_shape.csv   (one row per clip)
  -> outputs/footage_shape.png

Spread ratio = team_a spread / team_b spread in the same frame (see tactics/shape.py).
  > 1: team_a more spread out than team_b
  < 1: team_a more compact than team_b
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

from tactics import shape

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
MIN_PHASE_S = 2.0

clips = list(csv.DictReader(open(ROOT / "clips.csv")))
rows = []
for c in clips:
    path = ROOT / "viewer" / "clips" / f"{c['clip']}.json"
    if not path.exists():
        print(f"not tracked yet: {c['clip']}")
        continue
    track = shape.load_track(path)
    df = shape.frame_table(track, shape.match_teams(track, c["kit_a"], c["kit_b"]))
    a_ball, b_ball = df[df.possession == "a"], df[df.possession == "b"]
    rows.append({
        "clip": c["clip"], "team_a": c["team_a"], "team_b": c["team_b"],
        "score": f"{c['score_a']}-{c['score_b']}", "notes": c["notes"],
        "frames_used": len(df), "frames_total": len(track["frames"]),
        "share_a_ball": round(len(a_ball) / max(1, len(df)), 2),
        "share_b_ball": round(len(b_ball) / max(1, len(df)), 2),
        "ratio_all": df["ratio"].median(),
        # a phase needs at least MIN_PHASE_S seconds of frames to count
        "ratio_a_ball": a_ball["ratio"].median() if len(a_ball) >= MIN_PHASE_S * track["fps"] else np.nan,
        "ratio_b_ball": b_ball["ratio"].median() if len(b_ball) >= MIN_PHASE_S * track["fps"] else np.nan,
    })

res = pd.DataFrame(rows)
res.round(3).to_csv(OUT / "footage_shape.csv", index=False)
pd.set_option("display.width", 160)
print(res.drop(columns=["notes"]).round(2).to_string(index=False))

if len(res):
    A, B = res["team_a"].iloc[0], res["team_b"].iloc[0]
    both = res.dropna(subset=["ratio_a_ball", "ratio_b_ball"])
    print(f"\nclips with enough frames in both phases: {len(both)} of {len(res)}")
    print(f"median ratio, {A} in possession:  {res['ratio_a_ball'].median():.2f}")
    print(f"median ratio, {B} in possession: {res['ratio_b_ball'].median():.2f}")
    if len(both):
        print(f"clips where {A} were more spread with the ball than without: "
              f"{int((both['ratio_a_ball'] > both['ratio_b_ball']).sum())} of {len(both)}")

    fig, ax = plt.subplots(figsize=(10, 5.2))
    y = np.arange(len(res))[::-1]
    for yi, (_, r) in zip(y, res.iterrows()):
        if not np.isnan(r.ratio_a_ball) and not np.isnan(r.ratio_b_ball):
            ax.plot([r.ratio_b_ball, r.ratio_a_ball], [yi, yi], color="#bbbbbb", lw=2, zorder=1)
    ax.scatter(res["ratio_a_ball"], y, s=70, color="#c8102e", label=f"{A} have the ball", zorder=2)
    ax.scatter(res["ratio_b_ball"], y, s=70, color="#5b9bd5", label=f"{B} have the ball", zorder=2)
    ax.axvline(1, color="#444444", lw=1, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.clip}  ({r.score})" for r in res.itertuples()])
    ax.set_xscale("log")
    ax.set_xticks([0.5, 0.7, 1, 1.4, 2])
    ax.set_xticklabels(["0.5", "0.7", "1", "1.4", "2"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(f"{A} spread ÷ {B} spread (same frame)\n← {A} more compact      {A} more spread out →")
    ax.set_title(f"Team spread by phase, per clip (score shown as {A}-{B})", loc="left")
    ax.legend(loc="upper right", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "footage_shape.png", dpi=130)
    print("saved", OUT / "footage_shape.png")
