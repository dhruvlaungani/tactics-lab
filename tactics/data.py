"""Load StatsBomb open event data (free, cached locally in data/statsbomb/).

Data: https://github.com/statsbomb/open-data. Pitch coordinates are 120 x 80, with the team
in possession attacking towards x = 120; small y is that team's left.
"""
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import requests

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
CACHE = Path(__file__).resolve().parent.parent / "data" / "statsbomb"


def _get(path: str):
    f = CACHE / path
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(f"{BASE}/{path}", timeout=60)
        r.raise_for_status()
        f.write_bytes(r.content)
    return json.loads(f.read_text())


def competitions() -> pd.DataFrame:
    return pd.json_normalize(_get("competitions.json"))


def matches(competition_id: int, season_id: int, team: str | None = None) -> pd.DataFrame:
    df = pd.json_normalize(_get(f"matches/{competition_id}/{season_id}.json"))
    if team:
        df = df[(df["home_team.home_team_name"] == team) | (df["away_team.away_team_name"] == team)]
    return df.sort_values("match_date").reset_index(drop=True)


def events(match_id: int) -> pd.DataFrame:
    df = pd.json_normalize(_get(f"events/{match_id}.json"), sep=".")
    return df.assign(match_id=match_id).copy()  # copy: json_normalize leaves a fragmented frame


def lineups(match_id: int) -> list[dict]:
    return _get(f"lineups/{match_id}.json")


def passes(match_ids, team: str | None = None) -> pd.DataFrame:
    """All passes for the given matches with start/end coordinates."""
    out = []
    for mid in match_ids:
        ev = events(int(mid))
        p = ev[ev["type.name"] == "Pass"].copy()
        if team:
            p = p[p["team.name"] == team]
        p[["x", "y"]] = pd.DataFrame(p["location"].tolist(), index=p.index)
        p[["end_x", "end_y"]] = pd.DataFrame(p["pass.end_location"].tolist(), index=p.index)
        p["completed"] = p["pass.outcome.name"].isna() if "pass.outcome.name" in p else True
        out.append(p)
    return pd.concat(out, ignore_index=True).copy()


def display_names(match_ids) -> dict[str, str]:
    """Full name -> short label, using the name a player is known by ('Lauren', 'T. Henry')."""
    out = {}
    for mid in match_ids:
        for team in lineups(int(mid)):
            for p in team["lineup"]:
                known = p.get("player_nickname") or p["player_name"]
                words = known.split()
                out[p["player_name"]] = known if len(words) == 1 else f"{words[0][0]}. {words[-1]}"
    return out


def regular_starters(match_ids, team: str, n: int = 11) -> list[str]:
    """The n players who started most often for `team` across the matches (full names)."""
    starts = Counter()
    for mid in match_ids:
        for t in lineups(int(mid)):
            if t["team_name"] != team:
                continue
            for p in t["lineup"]:
                if any(pos.get("start_reason") == "Starting XI" for pos in p.get("positions", [])):
                    starts[p["player_name"]] += 1
    return [name for name, _ in starts.most_common(n)]
