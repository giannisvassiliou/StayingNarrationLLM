"""Sample seed entities by type and popularity band from Wikidata (no hand-picking).

    python experiments/sample_seeds.py --per-cell 3 --rng 20261127 --out experiments/seeds.tsv

Popularity = number of Wikipedia sitelinks. For each (type, band) cell the script
fetches up to --pool candidates that have an English Wikipedia article, then draws
--per-cell of them with a recorded random seed. Seeds are English Wikipedia titles,
so the same list is used for DBpedia and Wikidata.
Note for the paper: the candidate pool is the endpoint's first --pool matches (no
ORDER BY, which times out on large classes), so the frame is not uniformly random.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kgnarr.config import SETTINGS  # noqa: E402
from kgnarr.sparql import Sparql  # noqa: E402

TYPES = {"person": "Q5", "city": "Q515", "university": "Q3918", "film": "Q11424"}
BANDS = {"low": (5, 20), "mid": (20, 60), "high": (60, 100000)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-cell", type=int, default=3)
    ap.add_argument("--pool", type=int, default=400)
    ap.add_argument("--rng", type=int, default=20261127)
    ap.add_argument("--out", default="experiments/seeds.tsv")
    args = ap.parse_args()

    sp = Sparql(SETTINGS.wikidata_endpoint, SETTINGS.data_dir / "sparql-cache", timeout=120, send_format=False)
    rng = random.Random(args.rng)
    rows = []
    for tname, qid in TYPES.items():
        for band, (lo, hi) in BANDS.items():
            q = f"""PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX schema: <http://schema.org/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX wd: <http://www.wikidata.org/entity/>
SELECT ?item ?sl ?title WHERE {{
  ?item wdt:P31 wd:{qid} ; wikibase:sitelinks ?sl .
  FILTER(?sl >= {lo} && ?sl < {hi})
  ?article schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?title .
}} LIMIT {args.pool}"""
            res = sp.select(q)
            pool = sorted({(r["title"]["value"], r["item"]["value"].rsplit("/", 1)[-1], int(r["sl"]["value"]))
                           for r in res})
            pick = rng.sample(pool, min(args.per_cell, len(pool)))
            print(f"{tname:10s} {band:4s}: pool {len(pool):4d}, picked {len(pick)}")
            for title, q_, sl in pick:
                rows.append((title.replace(" ", "_"), q_, tname, band, sl))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        fh.write(f"# sampled with --per-cell {args.per_cell} --pool {args.pool} --rng {args.rng}\n")
        fh.write("title\tqid\ttype\tband\tsitelinks\n")
        for r in rows:
            fh.write("\t".join(map(str, r)) + "\n")
    print(f"{len(rows)} seeds written to {out}")


if __name__ == "__main__":
    main()
