"""Clubs, matches and footage clips.

  clubs/<slug>/club.yaml   name, StatsBomb names and seasons, kit colours by season
  clubs/<slug>/notes/*.md  public sources about how the club plays (see clubs/README.md)
  matches.csv              one row per match with footage
  clips.csv                usable stretches of that footage, one row each

In footage, team A is always the home side and team B the away side of the clip's match.
"""
import csv
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CLUBS = ROOT / "clubs"


@dataclass
class Club:
    slug: str
    name: str
    short_name: str
    statsbomb: dict = field(default_factory=dict)
    kits: dict = field(default_factory=dict)

    @property
    def folder(self) -> Path:
        return CLUBS / self.slug

    def statsbomb_seasons(self, match: str | None = None) -> list[dict]:
        """Seasons from club.yaml, optionally only those whose label contains `match`."""
        seasons = self.statsbomb.get("seasons", [])
        return [s for s in seasons if not match or match.lower() in s["label"].lower()]

    def kit(self, ref: str) -> dict:
        """ref is '<season>/<kit>', e.g. '2024-25/home'."""
        season, name = ref.split("/")
        try:
            return self.kits[season][name]
        except KeyError:
            raise KeyError(f"{self.slug}: no kit '{ref}' in club.yaml") from None


def club(slug: str) -> Club:
    path = CLUBS / slug / "club.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no club '{slug}': expected {path.relative_to(ROOT)}")
    d = yaml.safe_load(path.read_text())
    kits = {str(season): v for season, v in (d.get("kits") or {}).items()}
    return Club(slug, d["name"], d.get("short_name", d["name"][:3].upper()),
                d.get("statsbomb") or {}, kits)


def all_clubs() -> list[Club]:
    return [club(p.parent.name) for p in sorted(CLUBS.glob("*/club.yaml")) if not p.parent.name.startswith("_")]


def matches() -> dict[str, dict]:
    with open(ROOT / "matches.csv") as f:
        return {r["match_id"]: r for r in csv.DictReader(f)}


def clips() -> list[dict]:
    """clips.csv rows joined with their match, plus resolved club objects and kit colours."""
    ms = matches()
    out = []
    with open(ROOT / "clips.csv") as f:
        for r in csv.DictReader(f):
            m = ms.get(r["match_id"])
            if m is None:
                raise KeyError(f"clip {r['clip']}: match_id '{r['match_id']}' not in matches.csv")
            home, away = club(m["home"]), club(m["away"])
            out.append({
                **r, "match": m, "home": home, "away": away,
                "kit_a": home.kit(m["home_kit"])["shirt"], "kit_b": away.kit(m["away_kit"])["shirt"],
                "video_path": ROOT / "videos" / m["video"],
            })
    return out


def slugify(text: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in text.lower()).strip("-").replace("--", "-")
