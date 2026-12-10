"""Season passing network of a club's regular starting XI, from StatsBomb open data.

Usage: python scripts/passing_network.py --club arsenal [--season 2003/04]
  -> outputs/<club>/<season>_passing_network.png for each matching season in club.yaml
"""
import argparse

from tactics import clubs, data, passing

ap = argparse.ArgumentParser()
ap.add_argument("--club", required=True)
ap.add_argument("--season", default=None, help="part of a season label in club.yaml")
ap.add_argument("--min-passes", type=int, default=None, help="hide pairs below this (default: 1 per match)")
args = ap.parse_args()

club = clubs.club(args.club)
team = club.statsbomb.get("team")
seasons = club.statsbomb_seasons(args.season)
if not team or not seasons:
    raise SystemExit(f"{club.name}: no StatsBomb seasons in club.yaml matching {args.season!r}")

for s in seasons:
    m = data.matches(s["competition_id"], s["season_id"], team)
    labels = data.display_names(m["match_id"])
    regulars = data.regular_starters(m["match_id"], team)
    p = data.passes(m["match_id"], team=team)
    pos, pairs = passing.network(p, regulars, labels, min_passes=args.min_passes or len(m))
    print(f"{s['label']}: {len(m)} matches; regular XI: {', '.join(labels[r] for r in regulars)}")
    print(pairs.sort_values("count", ascending=False).head(8).to_string(index=False))
    ax = passing.plot_network(pos, pairs, f"{club.name}, {s['label']}: passing network of the regular XI ({len(m)} matches)")
    out = clubs.ROOT / "outputs" / club.slug
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{clubs.slugify(s['label'])}_passing_network.png"
    ax.figure.savefig(path, dpi=130, bbox_inches="tight")
    print("saved", path.relative_to(clubs.ROOT))
