"""Load StatsBomb open event data (free, cached locally in data/)."""
import json
from pathlib import Path

import pandas as pd
import requests

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
CACHE = Path(__file__).resolve().parent.parent / "data" / "statsbomb"

SEASONS = {"invincibles": (2, 44), "pl_2015_16": (2, 27)}  # (competition_id, season_id)


def _get(path: str):
    f = CACHE / path
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(f"{BASE}/{path}", timeout=60)
        r.raise_for_status()
        f.write_bytes(r.content)
    return json.loads(f.read_text())


def matches(season: str = "invincibles", team: str | None = "Arsenal") -> pd.DataFrame:
    comp, sid = SEASONS[season]
    df = pd.json_normalize(_get(f"matches/{comp}/{sid}.json"))
    if team:
        df = df[(df["home_team.home_team_name"] == team) | (df["away_team.away_team_name"] == team)]
    return df.sort_values("match_date").reset_index(drop=True)


def events(match_id: int) -> pd.DataFrame:
    df = pd.json_normalize(_get(f"events/{match_id}.json"), sep=".")
    df["match_id"] = match_id
    return df


def passes(match_ids, team: str | None = None) -> pd.DataFrame:
    """All passes for the given matches with start/end coordinates (pitch is 120 x 80)."""
    out = []
    for mid in match_ids:
        ev = events(mid)
        p = ev[ev["type.name"] == "Pass"].copy()
        if team:
            p = p[p["team.name"] == team]
        p[["x", "y"]] = pd.DataFrame(p["location"].tolist(), index=p.index)
        p[["end_x", "end_y"]] = pd.DataFrame(p["pass.end_location"].tolist(), index=p.index)
        p["completed"] = p.get("pass.outcome.name").isna() if "pass.outcome.name" in p else True
        out.append(p)
    return pd.concat(out, ignore_index=True)
