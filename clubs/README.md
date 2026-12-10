# Clubs

One folder per club, named by a lowercase slug (`arsenal`, `manchester-city`). Folders starting
with `_` are ignored; `_template/` is a starting point.

## Adding a club

1. Copy `_template/` to `clubs/<slug>/` and fill in `club.yaml`:
   - `name`, `short_name`
   - `statsbomb`: only if the club is in [StatsBomb open data](https://github.com/statsbomb/open-data).
     `team` must match StatsBomb's team name exactly; `competition_id` and `season_id` come
     from `data/statsbomb/competitions.json` (or `tactics.data.competitions()`).
   - `kits`: shirt (and optionally sleeves, shorts) colours by season. Footage tracking uses
     the shirt colour, so pick it as it looks on a TV broadcast, not the official swatch.
2. Run `python scripts/build_profile.py --club <slug>`.

An opponent that only appears in footage needs just `name`, `short_name` and the kit it wore.

## Notes

One Markdown file per source in `notes/`, named `YYYY-MM-DD-short-title.md` by publication
date. Front matter:

| Field | Required | Meaning |
|---|---|---|
| `source` | yes | publication and author |
| `url` | yes | link to the original |
| `date` | yes | publication date |
| `match` | no | `match_id` from `matches.csv`, if it is about one match |
| `kind` | no | match report, commentary, analysis, interview, statistics |
| `themes` | no | tags used to group notes in the profile, e.g. build-up, pressing, transitions, set-pieces |

Under a `## Claims` heading, list one claim per line (`- ...`) about how the team plays, in
your own words. These are what the event data and footage can be checked against over time.
Keep direct quotes short and attributed.
