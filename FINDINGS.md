# Findings

What the data shows so far, how much weight it can carry, and what would change it.
Updated as more matches and clips are added.

## 1. Arsenal 2003/04: passing (event data)

Source: StatsBomb open data, all 38 Premier League matches. Pitch maps put Arsenal
attacking left to right, so their left flank is at the top.

**The left side carried the build-up.** The heaviest passing links in the regular XI
(`outputs/arsenal/premier-league-2003-04_passing_network.png`) are Cole → Pires (336 completed passes), Pires → Henry (286)
and Cole → Vieira (249). Henry's average position is left of centre, consistent with him
drifting to the left channel rather than playing as a central striker.

**Pass types Arsenal used more than their opponents.** KMeans (k=40) on the start and end
points of about 40,000 completed passes from both teams in those matches
(`outputs/arsenal/premier-league-2003-04_pass_patterns.png`). Each cluster's share of Arsenal's passes, divided by its share
of their opponents' passes:

| Rate vs opponents | Pass type |
|---|---|
| 1.6× | short passes in their own half on the left, around the left-back area |
| 1.4× | short passes from around the centre circle, in all directions |
| 1.4× | short passes on the left flank near the halfway line |
| 1.3× | short central passes just inside their own half |
| 1.3× | passes from the right half-space into and around the box |
| 1.3× | short passes near their own box on the left |

The rates are relative to each team's total, so they describe Arsenal's passing mix, not
their volume (they also made more passes overall). Clusters are regions of start and end
points; they say nothing about the sequences that passes belonged to.

## 2. Arsenal 5-1 Man City: team shape (footage)

Source: one match, the extended highlights video. Nine continuous wide-angle stretches
(`clips.csv`) gave about 118 seconds of usable frames, meaning frames with 6–10 outfield players
of each team on screen and no close-up.

Measure: each team's spread on screen (how far its players are from the team's centre),
expressed as Arsenal's spread ÷ City's spread in the same frame. Possession is the team of the
player nearest the ball, smoothed over one second (`tactics/shape.py`). Results are in
`outputs/arsenal/footage_shape.csv` and `outputs/arsenal/footage_shape.png`.

A phase (Arsenal ball / City ball) only counts for a stretch if it lasted at least 2 seconds.

| Clip | Score | Arsenal ball | City ball | Ratio, all | Ratio, Arsenal ball | Ratio, City ball |
|---|---|---|---|---|---|---|
| 0:58 | 0-0 | 4% | 77% | 0.86 | – | 0.87 |
| 2:53 | 1-0 | 53% | 19% | 0.70 | 0.70 | – |
| 3:35 | 1-0 | 0% | 69% | 0.77 | – | 0.78 |
| 4:32 | 1-0 | 19% | 50% | 0.82 | 0.97 | 0.83 |
| 5:41 | 1-0 | 14% | 73% | 0.73 | 0.73 | 0.74 |
| 6:25 | 1-1 | 0% | 22% | 0.85 | – | – |
| 6:56 | 1-1 | 75% | 13% | 1.21 | 1.09 | – |
| 7:46 | 2-1 | 68% | 12% | 1.17 | 1.17 | 1.29 |
| 8:45 | 3-1 | 12% | 32% | 0.66 | – | 0.63 |

Observations:

- **In 7 of 9 stretches Arsenal were more compact than City** (ratio 0.66–0.86). Most of those
  are City possession, and a team in possession usually spreads out, so this alone does not
  single Arsenal out.
- **With the ball at 1-0, Arsenal still stayed at or below City's spread** in all three stretches
  with enough Arsenal possession (0.70, 0.73, 0.97). These spells were short and mostly in
  transition, while City were still spread from their own attack.
- **The two exceptions are the two stretches where Arsenal had the ball most** (6:56 and 7:46,
  about 70% possession each). Both came after City's equaliser and both ended in Arsenal goals.
  Across all nine stretches the link between Arsenal's possession share and the spread ratio
  is weak and not statistically meaningful (Spearman 0.32, p = 0.40, n = 9).
  "Arsenal spread out during sustained possession" is a hypothesis to test on more footage,
  not a finding.
- **Too little data to compare phases within a stretch.** Only 3 stretches have 2 seconds or
  more of both phases.

### How much to trust this

- **Sample.** One match, about two minutes of usable footage, chosen by a highlights editor.
  Highlights over-represent moves that ended in goals and chances; four of the nine stretches
  end in an Arsenal goal.
- **Screen space.** Spreads are measured on screen, not in metres. Comparing the two teams in
  the same frame cancels zoom, but perspective still compresses depth.
- **Possession label.** Spot-check of 12 random labelled frames: of the 5 where the ball was
  visible in that exact frame, 3 were clearly right, 2 were contested balls, none were wrong.
  The other 7 relied on smoothing from nearby frames and couldn't be checked by eye.
- **Team labels.** Errors found by inspecting rendered frames, and fixed:
  - substitutes warming up in bibs were counted as Arsenal; this had inflated one stretch's
    ratio from about 1.0 to 1.5
  - stewards in orange jackets were counted as Arsenal
  - goalkeepers were counted as outfield players: City's dark maroon kit is close to Arsenal red
  - a referee, a linesman and a coach were counted as City

  The fix was to recognise people by their whole kit rather than shirt hue alone. Each person's
  colour mix over shirt and shorts (`tactics/teams.py`) must match their team's typical mix,
  so a maroon goalkeeper doesn't pass as a red-white-white Arsenal player. Checked by eye on
  four clips: outfield players scored 0.71–0.90 similarity to their team, and goalkeepers,
  stewards, staff and officials 0.18–0.57; the cut-off is 0.6.

  Remaining known errors:
  - some genuine players are missed when shadow or blur makes their kit look different;
    this under-counts players rather than adding wrong ones
  - 8 frames still show more than 10 players for one team; the analysis skips them
  - one figure was unstable while the labelling was being fixed. City-possession spread in the
    6:56 stretch moved between 1.0 and 1.5, and rested on 34 frames, which is why phases now need
    2 seconds to count.

### What would firm it up

- Full-match footage instead of highlights: no selection bias, and long spells of each phase.
- Automatic pitch calibration on every frame, so shape is measured in metres and by pitch zone.
- More matches, including against teams that defend deep or press high, and different game states.
