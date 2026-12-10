"""Arsenal 2003/04 (Invincibles): season passing network of the regular XI.
Usage: python scripts/passing_network.py  -> outputs/passing_network.png
"""
from pathlib import Path

from tactics import data, passing

OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT.mkdir(exist_ok=True)

TEAM = "Arsenal"
REGULARS = ["Lehmann", "Laureano", "Campbell", "Touré", "Cole", "Ljungberg", "Vieira",
            "Gilberto", "Pir", "Bergkamp", "Henry"]

m = data.matches("invincibles", TEAM)
print(f"{len(m)} Arsenal matches")
p = data.passes(m["match_id"], team=TEAM)
p = p[p["player.name"].apply(lambda n: any(r in n for r in REGULARS))]
p = p[p["pass.recipient.name"].isna() | p["pass.recipient.name"].fillna("").apply(lambda n: any(r in n for r in REGULARS))]
short = lambda n: next(r for r in REGULARS if r in n).replace("Pir", "Pires").replace("Laureano", "Lauren")
p["player.name"] = p["player.name"].map(short)
p["pass.recipient.name"] = p["pass.recipient.name"].map(lambda n: short(n) if isinstance(n, str) else n)
pos, pairs = passing.network(p, min_passes=40)
print(pos.sort_values("x").round(1))
print(pairs.sort_values("count", ascending=False).head(10).to_string(index=False))
ax = passing.plot_network(pos, pairs, "Arsenal 2003/04 — season passing network (regular XI)")
ax.figure.savefig(OUT / "passing_network.png", dpi=130, bbox_inches="tight")
print("saved", OUT / "passing_network.png")
