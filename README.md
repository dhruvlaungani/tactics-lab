# tactics-lab

Studying how football teams play, starting with Arsenal, from three sources:

1. **Event data**: every pass, with pitch coordinates, from StatsBomb's free open data.
2. **Match footage**: players detected and tracked in broadcast video, to look at
   off-ball movement and team shape, which event data doesn't capture.
3. **Public commentary**: match reports and analysis, recorded as dated, linked notes.

Each club gets a profile that puts the three side by side:
[Arsenal](clubs/arsenal/profile.md).

The footage pipeline is not specific to Arsenal or to football. Basketball would need a court
drawing and landmarks in the viewer; the detection and tracking would stay the same.

## Setup

    python3 -m venv .venv
    .venv/bin/pip install -e .

Event data is downloaded on first use into `data/`. The YOLO detection weights are
downloaded on first use into `models/`. Neither is committed.

## Clubs

Everything about a club lives in `clubs/<slug>/` ([how to add one](clubs/README.md)):

- `club.yaml`: name, StatsBomb team name and seasons, kit colours by season
- `notes/`: one Markdown file per public source, with its link, date, themes and claims
- `profile.md`: generated; don't edit by hand

    python scripts/build_profile.py --club arsenal

The profile builder runs the event-data summary for every season in `club.yaml`, the
footage shape for every tracked clip involving the club, and lists the notes by theme.

## Event data

| Script | Output (in `outputs/<club>/`) | What it shows |
|---|---|---|
| `scripts/passing_network.py --club arsenal` | `<season>_passing_network.png` | Average positions and pass volumes between the season's 11 most frequent starters |
| `scripts/pass_patterns.py --club arsenal` | `<season>_pass_patterns.png`, `<season>_pass_types.csv` | KMeans (k=40) on pass start/end locations; the pass types the club used most relative to their opponents in the same matches |

Both take `--season` (part of a season label in `club.yaml`) to run one season only.
`tactics/events.py` holds the season measures used in profiles.

## Footage

Footage is not included in this repository: put your own video files in `videos/`.
Wide, continuous camera angles work best; replays and close-ups don't.

**1. Find usable stretches.**

    python footage/find_segments.py videos/match.mp4

Lists stretches with no camera cut and mostly pitch in view, and writes a contact sheet
(`outputs/segments_*.jpg`) with three frames per stretch. Check the sheet: a slow
crossfade into a replay can pass the automatic test.

**2. Record the match and the stretches.** Add the match to `matches.csv` (date, home and
away club slugs, which kit each wore, the video file name), then one row per stretch to
`clips.csv` with its `match_id`, start/end in seconds and the score at the time. Both clubs
need a `club.yaml` with those kits; the shirt colour is what the tracker looks for.
Team A is always the home side and team B the away side.

**3. Track and render.**

    python footage/run_clips.py

For each clip that hasn't been tracked yet:
- `footage/track.py` runs YOLO detection and ByteTrack to follow each person between frames.
  Team assignment uses what each person wears (`tactics/teams.py`). Their shirt hue gives
  a candidate team, and their whole colour mix over shirt and shorts must then match that
  team's typical player. Everyone else is "other" and is not drawn or measured: goalkeepers,
  referees, linesmen, coaches, stewards and substitutes in bibs. People standing off the
  grass are excluded too.
- `footage/render.py` writes `outputs/<clip>_tracked.mp4`. Each player gets a team-coloured
  ellipse with a track ID, a 2-second trail of their movement (corrected for camera panning),
  and lines to their two nearest teammates. The ball is marked when it is detected.

`--match <match_id>` limits a run to one match. `--reclassify` re-runs only the team assignment, from the
kit features stored with each track, without re-tracking the video.

Track IDs are labels made up by the tracker, not shirt numbers. When someone is hidden or
blurred for too long, they come back with a new ID.

**4. Viewer.**

    python -m http.server 8765 --directory viewer     # then open http://localhost:8765

Plays a tracked clip with overlays. *Calibrate pitch* lets you click 4 or more known pitch
points to get a synced top-down view. That view is only valid until the camera moves,
so it is most useful on static wide shots. `footage/make_demo.py` generates a synthetic clip
with known positions, for testing calibration without footage.

**5. Team shape.**

    python scripts/footage_shape.py --club arsenal   # -> outputs/arsenal/footage_shape.csv, .png

For every frame in which at least 6 players of each team are visible, it measures each team's
spread: the RMS distance of its players from the team's centre, on screen. It reports the
ratio of the two teams' spreads (the club's ÷ the opponent's). Both teams are filmed by the same camera
in the same frame, so the ratio cancels zoom. Possession is approximated by the team of the
player nearest the ball, smoothed over one second.

**6. Breakdown of one passage.**

    python footage/breakdown.py breakdowns/ars_mci_0058_press.yaml   # -> outputs/breakdown_*.mp4, .json

Slows down and pauses one passage of play and measures it in metres: players within
10 m of the ball, distances to the ball carrier, how many opponents are caught behind the
ball once it is won, and the time from winning it to the goal. At each pause the players are
cut out (YOLO segmentation) so the graphics sit on the grass beneath them. Each breakdown is a
YAML file in `breakdowns/` with a pitch calibration (pitch markings clicked in one frame),
the ball position where the detector missed it, and the play/pause script.

## Findings so far

See [FINDINGS.md](FINDINGS.md).

## Limitations

- On-screen measures are distorted by perspective: distances in depth are compressed.
  The fix is an automatic pitch-keypoint model that calibrates every frame, which would
  give positions in metres.
- Team assignment by kit fails when the two teams' kits are close in colour, and misses some
  players when shadow or motion blur changes how their kit looks.
- The ball is small and often missed, which limits the possession estimate.
- Highlights are a biased sample: they over-represent attacks that ended in goals and chances.
  Full-match footage would remove that bias.

## Data

Event data: [StatsBomb Open Data](https://github.com/statsbomb/open-data), used under its
terms, which ask for attribution to StatsBomb.

## Layout

    clubs/          one folder per club: club.yaml, notes/, generated profile.md
    tactics/        library code: clubs, data loading, season measures, passing networks,
                    team recognition, team-shape measures
    scripts/        analyses and the profile builder; write to outputs/<club>/
    footage/        segment finder, tracker, renderer, batch runner
    viewer/         browser viewer for tracked clips
    matches.csv     matches with footage
    clips.csv       usable stretches of that footage
    videos/         your footage (not committed)
    outputs/        figures and tables (rendered video and frames not committed)
