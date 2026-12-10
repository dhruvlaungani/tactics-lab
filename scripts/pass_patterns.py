"""Pass types a club used more than their opponents, from StatsBomb open data.

KMeans clusters every completed pass in the club's matches (both teams) by start and end
point; each cluster's share of the club's passes is compared with its share of the
opponents' passes (tactics/events.py).

Usage: python scripts/pass_patterns.py --club arsenal [--season 2003/04]
  -> outputs/<club>/<season>_pass_patterns.png and .csv
"""
import argparse

from mplsoccer import Pitch

from tactics import clubs, events

ap = argparse.ArgumentParser()
ap.add_argument("--club", required=True)
ap.add_argument("--season", default=None, help="part of a season label in club.yaml")
ap.add_argument("--k", type=int, default=40, help="number of pass types")
ap.add_argument("--top", type=int, default=6)
args = ap.parse_args()

club = clubs.club(args.club)
team = club.statsbomb.get("team")
seasons = club.statsbomb_seasons(args.season)
if not team or not seasons:
    raise SystemExit(f"{club.name}: no StatsBomb seasons in club.yaml matching {args.season!r}")

out = clubs.ROOT / "outputs" / club.slug
out.mkdir(parents=True, exist_ok=True)
for s in seasons:
    m, p = events.season_passes(team, s["competition_id"], s["season_id"])
    types = events.pass_types(p, k=args.k)
    passes = types.attrs["passes"]
    name = clubs.slugify(s["label"])
    types.round(3).to_csv(out / f"{name}_pass_types.csv")
    top = types.head(args.top)
    print(f"{s['label']} ({len(m)} matches)")
    print(top[["lift", "team", "opponents", "description"]].round(2).to_string())

    pitch = Pitch(pitch_type="statsbomb", pitch_color="#22312b", line_color="#c7d5cc")
    fig, axs = pitch.grid(nrows=2, ncols=3, figheight=9, title_height=0.1, grid_height=0.82, endnote_height=0, axis=False)
    for ax, (c, r) in zip(axs["pitch"].flat, top.iterrows()):
        sample = passes[(passes.cluster == c) & passes.is_team].sample(min(120, int(r.team)), random_state=0)
        pitch.arrows(sample.x, sample.y, sample.end_x, sample.end_y, width=1.2, headwidth=4,
                     color="#EF0107", alpha=0.45, ax=ax)
        ax.set_title(f"{r.lift:.1f}× opponents' rate · {int(r.team)} passes\n{r.description}",
                     color="white", fontsize=9)
    axs["title"].text(0.5, 0.5, f"{club.name}, {s['label']}: pass types used most relative to opponents (k={args.k})\n"
                      f"{club.name} attack left to right; their left flank is at the top",
                      ha="center", va="center", color="white", fontsize=12)
    fig.set_facecolor("#22312b")
    fig.savefig(out / f"{name}_pass_patterns.png", dpi=120, bbox_inches="tight")
    print("saved", (out / f"{name}_pass_patterns.png").relative_to(clubs.ROOT))
