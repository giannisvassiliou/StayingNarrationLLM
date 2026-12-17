"""Compare selectors on the candidates already fetched by `prepare` (no SPARQL, no LLM).

    python experiments/compare_selectors.py --config experiments/config_small.json \
        --selectors random ppr connected-ppr connected-diverse
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kgnarr import kg, selectors  # noqa: E402
from kgnarr.sources import get_source  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="experiments/config.json")
    ap.add_argument("--selectors", nargs="+", default=["random", "ppr", "connected-ppr", "connected-diverse"])
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out = Path(cfg["out"])
    for d in sorted((out / "selections").glob("*/*")):
        any_sel = next(iter(sorted(d.glob("*.json"))), None)
        if any_sel is None:
            continue
        sel = json.loads(any_sel.read_text(encoding="utf-8"))
        cand = kg.get_candidate(get_source(d.parent.name), sel["seed"]["uri"], sel["hops"])
        picks = {}
        print(f"\n{d.parent.name}/{d.name}: {len(cand['triples'])} candidate triples")
        for s in args.selectors:
            ch, dg = selectors.select(cand, s, cfg["budget"], cfg["per_relation"],
                                      cfg.get("literal_slots", 0))
            picks[s] = {t["id"] for t in ch}
            print(f"  {s:18s} hops={dg.get('hop_counts')}  relations={dg.get('relation_diversity')}  "
                  f"top={dg.get('top_relation')} ({dg.get('top_relation_share')})  "
                  f"connected={dg.get('connected_fraction')}  literals={dg.get('literal_fraction')}  "
                  f"reserved={dg.get('reserved_literals')}")
        for a, b in combinations(args.selectors, 2):
            print(f"  overlap {a} / {b}: {len(picks[a] & picks[b])}/{cfg['budget']}")


if __name__ == "__main__":
    main()
