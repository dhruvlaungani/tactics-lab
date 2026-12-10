"""Team shape from footage, for one club across every tracked clip it appears in.

Usage: python scripts/footage_shape.py --club arsenal
  -> outputs/<club>/footage_shape.csv   (one row per clip)
  -> outputs/<club>/footage_shape.png

Spread ratio = the club's spread / the opponent's spread in the same frame (tactics/shape.py).
  < 1: the club more compact than the opponent
  > 1: the club more spread out
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

from tactics import clubs, shape

ROOT = clubs.ROOT


def club_clips(slug: str) -> pd.DataFrame:
    """One row per tracked clip involving the club, measured from the club's point of view."""
    rows = []
    for c in clubs.clips():
        if slug not in (c["home"].slug, c["away"].slug):
            continue
        path = ROOT / "viewer" / "clips" / f"{c['clip']}.json"
        if not path.exists():
            continue
        home = c["home"].slug == slug
        opponent = c["away"] if home else c["home"]
        own_score, opp_score = (c["score_home"], c["score_away"]) if home else (c["score_away"], c["score_home"])
        m = c["match"]
        rows.append({
            "clip": c["clip"], "match_id": c["match_id"], "date": m["date"], "competition": m["competition"],
            "opponent": opponent.name, "venue": "home" if home else "away",
            "score": f"{own_score}-{opp_score}", "notes": c["notes"],
            **shape.clip_summary(shape.load_track(path), focus="a" if home else "b"),
        })
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame, club_name: str, path):
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(df) + 1.6))
    y = np.arange(len(df))[::-1]
    for yi, r in zip(y, df.itertuples()):
        if not np.isnan(r.ratio_own_ball) and not np.isnan(r.ratio_opp_ball):
            ax.plot([r.ratio_opp_ball, r.ratio_own_ball], [yi, yi], color="#bbbbbb", lw=2, zorder=1)
    ax.scatter(df["ratio_own_ball"], y, s=70, color="#c8102e", label=f"{club_name} have the ball", zorder=2)
    ax.scatter(df["ratio_opp_ball"], y, s=70, color="#5b9bd5", label="opponent have the ball", zorder=2)
    ax.scatter(df["ratio_all"], y, s=120, marker="|", color="#444444", label="all frames", zorder=3)
    ax.axvline(1, color="#444444", lw=1, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.clip}  v {r.opponent} ({r.score})" for r in df.itertuples()])
    ax.set_xscale("log")
    ax.set_xticks([0.5, 0.7, 1, 1.4, 2])
    ax.set_xticklabels(["0.5", "0.7", "1", "1.4", "2"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(f"{club_name} spread ÷ opponent spread (same frame)\n"
                  f"← {club_name} more compact      {club_name} more spread out →")
    ax.set_title(f"{club_name}: team spread by phase, per clip (score from {club_name}'s side)", loc="left")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--club", required=True, help="club slug, e.g. arsenal")
    args = ap.parse_args()
    club = clubs.club(args.club)
    df = club_clips(club.slug)
    if df.empty:
        raise SystemExit(f"no tracked clips involving {club.name}")
    out = ROOT / "outputs" / club.slug
    out.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(out / "footage_shape.csv", index=False)
    plot(df, club.name, out / "footage_shape.png")
    pd.set_option("display.width", 180)
    print(df.drop(columns=["notes", "match_id", "competition", "date"]).round(2).to_string(index=False))
    print("saved", (out / "footage_shape.png").relative_to(ROOT))
