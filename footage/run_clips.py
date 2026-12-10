"""Track (and render) every clip listed in clips.csv.

  python footage/run_clips.py            # only clips not tracked yet
  python footage/run_clips.py --force    # redo all
  python footage/run_clips.py --no-render
  python footage/run_clips.py --reclassify   # redo team assignment from stored kit features

Videos are looked up in videos/. kit_a / kit_b are the shirt colours of team_a / team_b.
"""
import argparse
import csv
import subprocess
import json
import sys
from pathlib import Path

from tactics import teams

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--force", action="store_true")
ap.add_argument("--no-render", action="store_true")
ap.add_argument("--reclassify", action="store_true", help="re-run team assignment only (no tracking)")
args = ap.parse_args()

rows = list(csv.DictReader(open(ROOT / "clips.csv")))
for r in rows:
    out = ROOT / "viewer" / "clips" / f"{r['clip']}.json"
    if args.reclassify:
        d = json.loads(out.read_text())
        if "track_features" not in d:  # tracked before shirt+shorts features: recompute from the clip
            d["track_features"] = teams.features_from_video(d, str(out.with_suffix(".mp4")))
            d.pop("track_colour", None), d.pop("track_hue", None)
        d["team_of"], d["teams"] = teams.classify(d["track_features"], r["kit_a"], r["kit_b"], d.get("track_on_pitch"))
        d["kits"] = {"A": r["kit_a"], "B": r["kit_b"]}
        out.write_text(json.dumps(d))
        print(f"reclassified {r['clip']}:", {g: list(d["team_of"].values()).count(g) for g in ("A", "B", "other")})
        if not args.no_render:
            subprocess.run([sys.executable, str(ROOT / "footage" / "render.py"), r["clip"]], check=True)
        continue
    if out.exists() and not args.force:
        print(f"skip {r['clip']} (already tracked)")
        continue
    video = ROOT / "videos" / r["video"]
    if not video.exists():
        print(f"missing video for {r['clip']}: {video}")
        continue
    print(f"== {r['clip']}  {r['start_s']}s -> {r['end_s']}s")
    subprocess.run([sys.executable, str(ROOT / "footage" / "track.py"), str(video), "--start", r["start_s"],
                    "--end", r["end_s"], "--name", r["clip"], "--kit-a", r["kit_a"], "--kit-b", r["kit_b"]], check=True)
    if not args.no_render:
        subprocess.run([sys.executable, str(ROOT / "footage" / "render.py"), r["clip"]], check=True)
