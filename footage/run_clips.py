"""Track (and render) every clip listed in clips.csv.

  python footage/run_clips.py                # only clips not tracked yet
  python footage/run_clips.py --force        # redo all
  python footage/run_clips.py --no-render
  python footage/run_clips.py --reclassify   # redo team assignment from stored kit features
  python footage/run_clips.py --match ars-mci-2025-02-02   # only one match

Each clip's video and kits come from its match in matches.csv and the clubs' club.yaml.
Team A is the home side, team B the away side.
"""
import argparse
import json
import subprocess
import sys

from tactics import clubs, teams

ROOT = clubs.ROOT
ap = argparse.ArgumentParser()
ap.add_argument("--force", action="store_true")
ap.add_argument("--no-render", action="store_true")
ap.add_argument("--reclassify", action="store_true", help="re-run team assignment only (no tracking)")
ap.add_argument("--match", default=None, help="only clips from this match_id")
args = ap.parse_args()


def render(clip: str):
    if not args.no_render:
        subprocess.run([sys.executable, str(ROOT / "footage" / "render.py"), clip], check=True)


for c in clubs.clips():
    if args.match and c["match_id"] != args.match:
        continue
    out = ROOT / "viewer" / "clips" / f"{c['clip']}.json"

    if args.reclassify:
        if not out.exists():
            print(f"skip {c['clip']} (not tracked yet)")
            continue
        d = json.loads(out.read_text())
        if "track_features" not in d:  # tracked before shirt+shorts features: recompute from the clip
            d["track_features"] = teams.features_from_video(d, str(out.with_suffix(".mp4")))
            d.pop("track_colour", None), d.pop("track_hue", None)
        d["team_of"], d["teams"] = teams.classify(d["track_features"], c["kit_a"], c["kit_b"], d.get("track_on_pitch"))
        d["kits"] = {"A": c["kit_a"], "B": c["kit_b"]}
        out.write_text(json.dumps(d))
        print(f"reclassified {c['clip']}:", {g: list(d["team_of"].values()).count(g) for g in ("A", "B", "other")})
        render(c["clip"])
        continue

    if out.exists() and not args.force:
        print(f"skip {c['clip']} (already tracked)")
        continue
    if not c["video_path"].exists():
        print(f"missing video for {c['clip']}: {c['video_path'].relative_to(ROOT)}")
        continue
    print(f"== {c['clip']}  {c['start_s']}s -> {c['end_s']}s")
    subprocess.run([sys.executable, str(ROOT / "footage" / "track.py"), str(c["video_path"]),
                    "--start", c["start_s"], "--end", c["end_s"], "--name", c["clip"],
                    "--kit-a", c["kit_a"], "--kit-b", c["kit_b"]], check=True)
    render(c["clip"])
