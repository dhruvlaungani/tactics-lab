# tactics-lab

Studying how Arsenal play, from two sources:

1. **Event data**: every pass, with pitch coordinates, from StatsBomb's free open data.
2. **Match footage**: players detected and tracked in broadcast video, to look at
   off-ball movement and team shape, which event data doesn't capture.

The footage pipeline is not specific to Arsenal or to football. Basketball would need a court
drawing and landmarks in the viewer; the detection and tracking would stay the same.

## Setup

    python3 -m venv .venv
    .venv/bin/pip install -e .

Event data is downloaded on first use into `data/`. The YOLO detection weights are
downloaded on first use into `models/`. Neither is committed.

## Event data

| Script | Output | What it shows |
|---|---|---|
| `scripts/passing_network.py` | `outputs/passing_network.png` | Average positions and pass volumes between the regular XI, Arsenal 2003/04 (38 matches) |
| `scripts/pass_patterns.py` | `outputs/pass_patterns.png` | KMeans (k=40) on pass start/end locations; the pass types Arsenal used most relative to their opponents in the same matches |

`tactics/data.py` also loads the full 2015/16 Premier League (`data.matches("pl_2015_16")`)
for comparisons against the rest of the league.

## Footage

Footage is not included in this repository: put your own video files in `videos/`.
Wide, continuous camera angles work best; replays and close-ups don't.

**1. Find usable stretches.**

    python footage/find_segments.py videos/match.mp4

Lists stretches with no camera cut and mostly pitch in view, and writes a contact sheet
(`outputs/segments_*.jpg`) with three frames per stretch. Check the sheet: a slow
crossfade into a replay can pass the automatic test.

**2. Record them in `clips.csv`**: one row per stretch, with start/end in seconds, the
two teams, their shirt colours as hex, and the score at the time.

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

`python footage/run_clips.py --reclassify` re-runs only the team assignment, from the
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

    python scripts/footage_shape.py     # -> outputs/footage_shape.csv, outputs/footage_shape.png

For every frame in which at least 6 players of each team are visible, it measures each team's
spread: the RMS distance of its players from the team's centre, on screen. It reports the
ratio of the two teams' spreads (team A ÷ team B). Both teams are filmed by the same camera
in the same frame, so the ratio cancels zoom. Possession is approximated by the team of the
player nearest the ball, smoothed over one second.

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

    tactics/        library code: data loading, passing networks, team-shape measures
    scripts/        analyses that produce outputs/
    footage/        segment finder, tracker, renderer, batch runner
    viewer/         browser viewer for tracked clips
    clips.csv       footage segments used in the analysis
    videos/         your footage (not committed)
    outputs/        figures and tables (rendered video and frames not committed)
