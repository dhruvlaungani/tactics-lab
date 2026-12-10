"""Write clubs/<club>/profile.md from everything the repo knows about a club.

  1. Event data (StatsBomb open data), per season listed in club.yaml
  2. Footage: team shape across every tracked clip the club appears in
  3. Notes: public commentary in clubs/<club>/notes/, grouped by theme

Usage: python scripts/build_profile.py --club arsenal [--skip-events]
Run scripts/passing_network.py and scripts/pass_patterns.py first if you want their charts
linked; the profile links any chart that exists in outputs/<club>/.
"""
import argparse
import datetime as dt
import re
from collections import defaultdict

import numpy as np
import yaml

from tactics import clubs, data, events

import importlib.util
_spec = importlib.util.spec_from_file_location("footage_shape", clubs.ROOT / "scripts" / "footage_shape.py")
footage_shape = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(footage_shape)


def read_note(path):
    text = path.read_text()
    m = re.match(r"---\n(.*?)\n---\n(.*)", text, re.S)
    if not m:
        raise ValueError(f"{path}: missing front matter")
    meta, body = yaml.safe_load(m.group(1)), m.group(2)
    for key in ("source", "url", "date"):
        if not meta.get(key):
            raise ValueError(f"{path.name}: front matter needs '{key}'")
    claims_part = body.split("## Claims", 1)[1] if "## Claims" in body else ""
    meta["claims"] = [l[2:].strip() for l in claims_part.splitlines() if l.startswith("- ")]
    meta["file"] = path.name
    return meta


def md_table(df, floatfmt="{:.1f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join([""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def event_section(club, out):
    team = club.statsbomb.get("team")
    seasons = club.statsbomb_seasons()
    if not team or not seasons:
        return ["No event data configured in club.yaml."]
    lines = []
    for s in seasons:
        m, p = events.season_passes(team, s["competition_id"], s["season_id"])
        labels = data.display_names(m["match_id"])
        name = clubs.slugify(s["label"])
        lines += [f"### {s['label']} ({len(m)} matches)", ""]
        regulars = data.regular_starters(m["match_id"], team)
        lines += [f"Most frequent starters: {', '.join(labels[r] for r in regulars)}.", ""]
        lines += [md_table(events.summary(m, p).rename(columns={"team": club.name})), ""]
        pairs = events.top_pairs(p, labels, n=6)
        lines += ["Most frequent completed passing pairs: "
                  + "; ".join(f"{r['from']} → {r['to']} ({r['completed passes']})" for _, r in pairs.iterrows()) + ".", ""]
        types_csv = out / f"{name}_pass_types.csv"
        if types_csv.exists():
            import pandas as pd
            t = pd.read_csv(types_csv).sort_values("lift", ascending=False).head(5)
            lines += ["Pass types used most relative to opponents (KMeans, from `scripts/pass_patterns.py`):", ""]
            lines += [f"- {r.description}: {r.lift:.1f}× the opponents' rate ({int(r.team)} passes)" for r in t.itertuples()]
            lines += [""]
        for chart in ("passing_network", "pass_patterns"):
            f = out / f"{name}_{chart}.png"
            if f.exists():
                lines += [f"![{chart.replace('_', ' ')}](../../outputs/{club.slug}/{f.name})", ""]
    return lines


def footage_section(club):
    df = footage_shape.club_clips(club.slug)
    if df.empty:
        return ["No tracked footage yet."]
    n_matches = df["match_id"].nunique()
    lines = [f"{len(df)} clips from {n_matches} match{'es' if n_matches > 1 else ''}, "
             f"{df['seconds_used'].sum():.0f} s of usable wide-angle frames. "
             f"Spread ratio = {club.name}'s spread ÷ the opponent's in the same frame "
             f"(below 1: {club.name} more compact). A phase needs 2 s of frames to count.", ""]
    lines += [f"| Clip | Opponent | Venue | Score | {club.name} ball | Opponent ball | Ratio, all | Ratio, own ball | Ratio, opponent ball |",
              "|---|---|---|---|---|---|---|---|---|"]
    f = lambda v: "–" if np.isnan(v) else f"{v:.2f}"
    for r in df.itertuples():
        lines.append(f"| {r.clip} | {r.opponent} | {r.venue} | {r.score} | {r.share_own_ball:.0%} | "
                     f"{r.share_opp_ball:.0%} | {f(r.ratio_all)} | {f(r.ratio_own_ball)} | {f(r.ratio_opp_ball)} |")
    own, opp = df["ratio_own_ball"].dropna(), df["ratio_opp_ball"].dropna()
    lines += ["",
              f"- More compact than the opponent in {(df.ratio_all < 1).sum()} of {len(df)} clips.",
              f"- Median ratio with the ball: {own.median():.2f} ({len(own)} clips); "
              f"without it: {opp.median():.2f} ({len(opp)} clips)." if len(own) and len(opp) else
              "- Not enough clips with both phases to compare.",
              ""]
    if (clubs.ROOT / "outputs" / club.slug / "footage_shape.png").exists():
        lines += [f"![footage shape](../../outputs/{club.slug}/footage_shape.png)", ""]
    return lines


def notes_section(club):
    paths = sorted((club.folder / "notes").glob("*.md"))
    if not paths:
        return ["No notes yet. Add one per source in `notes/` (see `clubs/_template/notes/`)."]
    notes = [read_note(p) for p in paths]
    by_theme = defaultdict(list)
    for n in notes:
        for t in n.get("themes") or ["untagged"]:
            by_theme[t].append(n)
    lines = [f"{len(notes)} source{'s' if len(notes) > 1 else ''}. "
             "Claims are as the sources state them; they are not checked by this repo unless "
             "the event-data or footage sections above say so.", ""]
    for theme in sorted(by_theme):
        lines += [f"**{theme}**: " + ", ".join(f"[{n['source']}, {n['date']}](notes/{n['file']})" for n in by_theme[theme]), ""]
    lines += ["#### Claims by source", ""]
    for n in notes:
        lines += [f"[{n['source']}]({n['url']}), {n['date']}" + (f", match `{n['match']}`" if n.get("match") else ""), ""]
        lines += [f"- {c}" for c in n["claims"]] + [""]
    return lines


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--club", required=True)
    ap.add_argument("--skip-events", action="store_true", help="skip the StatsBomb section (faster)")
    args = ap.parse_args()
    club = clubs.club(args.club)
    out = clubs.ROOT / "outputs" / club.slug
    out.mkdir(parents=True, exist_ok=True)

    doc = [f"# {club.name}: profile", "",
           f"Generated by `scripts/build_profile.py --club {club.slug}` on {dt.date.today()}. "
           "Edit the sources (club.yaml, notes/, matches.csv, clips.csv), not this file.", ""]
    if not args.skip_events:
        doc += ["## Event data (StatsBomb open data)", ""] + event_section(club, out)
    doc += ["## Footage", ""] + footage_section(club)
    doc += ["## Public commentary", ""] + notes_section(club)
    path = club.folder / "profile.md"
    path.write_text("\n".join(doc).rstrip() + "\n")
    print("wrote", path.relative_to(clubs.ROOT))
