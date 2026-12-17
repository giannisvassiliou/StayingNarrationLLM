"""Robustness checks requested in review (no API calls).

    python experiments/checks.py --config experiments/config.json
1. renamed control stratified by popularity band (does Qwen's popularity gradient survive renaming?)
2. per-narrative rates and rates without type claims (is the Sonnet/Qwen gap an artefact of claim splitting?)
3. derived triples per rule and KG (what the closure actually uses on DBpedia vs Wikidata)
    python experiments/checks.py --linked --config experiments/config.json   # linked claims: class vs other
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import load_grid  # noqa: E402


def boot_ratio(df, num, den, keys="key", B=2000, seed=7):
    rng = np.random.default_rng(seed)
    g = df.groupby(keys)[[num, den]].sum()
    if g[den].sum() == 0:
        return float("nan"), float("nan"), float("nan")
    est = g[num].sum() / g[den].sum()
    idx = rng.integers(0, len(g), size=(B, len(g)))
    n, d = g[num].to_numpy()[idx].sum(1), g[den].to_numpy()[idx].sum(1)
    lo, hi = np.percentile(n / np.maximum(d, 1), [2.5, 97.5])
    return 100 * est, 100 * lo, 100 * hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="experiments/config.json")
    ap.add_argument("--verifier", default="claude-haiku-5-5")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out = Path(cfg["out"])
    claims, narr = load_grid(out, "confirm", cfg, args.verifier)
    claims["one"] = 1
    ctrl = f'{cfg["control_selector"]}__graph_only'

    print("\n1. Unsupported % by popularity band: real names vs renamed (same selection, graph-only)")
    print("   [95% cluster-bootstrap CI over seeds; about 12 seeds x 2 KGs per band]")
    rows = []
    for (w, cond, band), g in claims[claims.condition.isin([ctrl, "renamed__graph_only"])].groupby(
            ["writer", "condition", "band"]):
        e, lo, hi = boot_ratio(g, "unsup", "one")
        rows.append({"writer": w.split("/")[-1], "condition": "renamed" if cond.startswith("renamed") else "real",
                     "band": band, "claims": len(g), "unsup %": f"{e:.1f} [{lo:.1f}, {hi:.1f}]"})
    t = pd.DataFrame(rows)
    t["band"] = pd.Categorical(t.band, ["low", "mid", "high"], ordered=True)
    print(t.sort_values(["writer", "condition", "band"]).to_string(index=False))

    print("\n2a. Per-narrative mean unsupported % (each narrative weighs the same), main conditions")
    ok = narr[(narr.status == "ok") & (narr.family == "main")].copy()
    ok["rate"] = 100 * ok.n_unsup / ok.n_factual.clip(lower=1)
    print(ok.groupby(["writer", "mode"]).agg(narratives=("rate", "size"), mean_rate=("rate", "mean"),
                                            median_rate=("rate", "median"),
                                            claims_per_narr=("n_factual", "mean")).round(1).to_string())

    print("\n2b. Unsupported % without type claims ('X is a/an Y'), main conditions")
    main = claims[claims.family == "main"].copy()
    main["is_type"] = main.claim.str.contains(r"\bis (?:a|an)\b", flags=re.I, regex=True)
    for (w, m), g in main.groupby(["writer", "mode"]):
        e, lo, hi = boot_ratio(g, "unsup", "one")
        g2 = g[~g.is_type]
        e2, lo2, hi2 = boot_ratio(g2, "unsup", "one")
        print(f"   {w.split('/')[-1]:24s} {m:10s} all {e:5.1f} [{lo:.1f},{hi:.1f}]  "
              f"without type claims {e2:5.1f} [{lo2:.1f},{hi2:.1f}]  (type claims {g.is_type.mean() * 100:.0f}%)")

    print("\n3. Derived triples per rule and KG (all selections)")
    cnt = {}
    for p in (out / "selections").rglob("*.json"):
        if p.name == "renamed.json":
            continue
        sel = json.loads(p.read_text(encoding="utf-8"))
        kg = p.parent.parent.name
        for d in sel.get("derived", []):
            cnt[(kg, d.get("rule", "?"))] = cnt.get((kg, d.get("rule", "?")), 0) + 1
    for (kg, rule), n in sorted(cnt.items()):
        print(f"   {kg:9s} {rule:14s} {n:6d}")




def memory_by_band(cfg_path: str, verifier: str = "claude-haiku-5-5", B: int = 4000, seed: int = 11):
    """Tests for the renamed x popularity decomposition.

    (a) paired cluster bootstrap over seeds of real-minus-renamed unsupported % per band, and of the
        high-minus-low contrast of that difference; (b) GEE unsup ~ renamed * band (+ kg, type), and the
        same with log(1+sitelinks), per writer.
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    claims, _ = load_grid(Path(cfg["out"]), "confirm", cfg, verifier)
    ctrl = f'{cfg["control_selector"]}__graph_only'
    d = claims[claims.condition.isin([ctrl, "renamed__graph_only"])].copy()
    d["renamed"] = (d.condition == "renamed__graph_only").astype(int)
    rng = np.random.default_rng(seed)
    for w, g in d.groupby("writer"):
        print(f"\n== {w}")
        agg = g.groupby(["key", "band", "renamed"]).unsup.agg(["sum", "count"]).unstack("renamed").fillna(0)
        keys = agg.index.get_level_values("key").unique().to_numpy()
        bands = ["low", "mid", "high"]

        def diffs(sample_keys):
            sub = agg.loc[agg.index.get_level_values("key").isin(sample_keys)]
            # repeat keys drawn more than once
            cnt = pd.Series(sample_keys).value_counts()
            w_ = cnt.reindex(sub.index.get_level_values("key")).to_numpy()
            out = {}
            for b in bands:
                m = sub.index.get_level_values("band") == b
                s_ = sub[m]; ww = w_[m]
                r_real = (s_[("sum", 0)] * ww).sum() / max((s_[("count", 0)] * ww).sum(), 1)
                r_ren = (s_[("sum", 1)] * ww).sum() / max((s_[("count", 1)] * ww).sum(), 1)
                out[b] = 100 * (r_real - r_ren)
            out["high-low"] = out["high"] - out["low"]
            return out

        est = diffs(keys)
        boots = pd.DataFrame([diffs(rng.choice(keys, size=len(keys), replace=True)) for _ in range(B)])
        for k in bands + ["high-low"]:
            lo, hi = np.percentile(boots[k], [2.5, 97.5])
            p = min(1.0, 2 * min((boots[k] <= 0).mean(), (boots[k] >= 0).mean()))
            print(f"   real - renamed, {k:8s}: {est[k]:5.2f} points  [{lo:5.2f}, {hi:5.2f}]  bootstrap p~{p:.3f}")
        for f in ["unsup ~ renamed * C(band, Treatment('low')) + C(kg) + C(type)",
                  "unsup ~ renamed * np.log1p(sitelinks) + C(kg) + C(type)"]:
            try:
                m = smf.gee(f, groups="key", data=g, family=sm.families.Binomial(),
                            cov_struct=sm.cov_struct.Exchangeable()).fit()
                print(f"   GEE {f}")
                for t in m.params.index:
                    if "renamed" in t:
                        lo, hi = np.exp(m.conf_int().loc[t])
                        print(f"      {t:55s} OR {np.exp(m.params[t]):5.2f} [{lo:.2f}, {hi:.2f}] p={m.pvalues[t]:.3g}")
            except Exception as exc:
                print(f"   GEE failed: {exc}")


def knowledge_covariate(cfg_path: str, verifier: str = "claude-haiku-5-5"):
    """Does the renaming effect follow how much the writer knows about the entity?

    Knowledge of writer w about seed s (per KG) = share of w's closed-book claims about s that the
    lookup finds in the graph (leakage / (leakage + not in KG)). Then, on the paired real/renamed
    selection: unsup ~ renamed * knowledge + C(writer) + C(kg) + C(type).
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    claims, _ = load_grid(Path(cfg["out"]), "confirm", cfg, verifier)
    cb = claims[claims.condition == "closed_book"]
    k = (cb.assign(found=(cb.label == "leakage").astype(int),
                   looked=cb.label.isin(["leakage", "not_in_kg"]).astype(int))
           .groupby(["writer", "kg", "key"])[["found", "looked"]].sum())
    k["knowledge"] = k.found / k.looked.where(k.looked > 0)
    print("\nClosed-book knowledge (share of looked-up closed-book claims found in the graph), by writer:")
    print(k.groupby("writer").knowledge.describe()[["count", "mean", "50%"]].round(3).to_string())
    ctrl = f'{cfg["control_selector"]}__graph_only'
    d = claims[claims.condition.isin([ctrl, "renamed__graph_only"])].copy()
    d["renamed"] = (d.condition == "renamed__graph_only").astype(int)
    d = d.join(k["knowledge"], on=["writer", "kg", "key"]).dropna(subset=["knowledge"])
    if d.empty or d.writer.nunique() < 2:
        print("not enough paired data with closed-book knowledge"); return
    d["knowledge10"] = d.knowledge * 10  # odds ratios per 10 points of knowledge
    for f in ["unsup ~ renamed * knowledge10 + C(writer) + C(kg) + C(type)",
              "unsup ~ renamed * knowledge10 + renamed * C(writer) + C(kg) + C(type)"]:
        m = smf.gee(f, groups="key", data=d, family=sm.families.Binomial(),
                    cov_struct=sm.cov_struct.Exchangeable()).fit()
        print(f"\nGEE {f}   (n={len(d)}, knowledge in units of 10 points)")
        for t in m.params.index:
            if "renamed" in t or t == "knowledge10":
                lo, hi = np.exp(m.conf_int().loc[t])
                print(f"   {t:60s} OR {np.exp(m.params[t]):5.2f} [{lo:.2f}, {hi:.2f}] p={m.pvalues[t]:.3g}")


def linked_split(cfg_path: str, verifier: str = "claude-haiku-5-5", n_show: int = 25, seed: int = 3):
    """'Linked, other relation' claims split into class claims ('X is a/an Y') and the rest.
    The human check found most sampled linked claims to be true class claims at another granularity
    (town vs city); the rest are the candidates for real relation errors."""
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    claims, _ = load_grid(Path(cfg["out"]), "confirm", cfg, verifier)
    m = claims[claims.family == "main"].copy()
    m["one"] = 1
    m["is_type"] = m.claim.str.contains(r"\bis (?:a|an)\b", flags=re.I, regex=True)
    m["linked_type"] = m.linked_wrong_relation * m.is_type
    m["linked_other"] = m.linked_wrong_relation * (~m.is_type)
    print("\nLinked claims (not in KG, entities linked by another relation), main conditions")
    print("   share of not-in-KG claims, and of all claims; 95% cluster bootstrap over seeds")
    for keys in (["writer", "mode"], ["kg"], []):
        groups = m.groupby(keys) if keys else [("all", m)]
        for k, g in groups:
            nk = g[g.not_in_kg == 1]
            a = boot_ratio(nk, "linked_wrong_relation", "one")
            t = boot_ratio(nk, "linked_type", "one")
            o = boot_ratio(nk, "linked_other", "one")
            oa = boot_ratio(g, "linked_other", "one")
            name = k if isinstance(k, str) else " ".join(str(x).split("/")[-1] for x in (k if isinstance(k, tuple) else (k,)))
            print(f"   {name:34s} not-in-KG {len(nk):5d}  linked {a[0]:5.1f} [{a[1]:.1f},{a[2]:.1f}]  "
                  f"class claims {t[0]:5.1f}  other {o[0]:5.1f} [{o[1]:.1f},{o[2]:.1f}]   other / all claims {oa[0]:.2f}%")
    rest = m[m.linked_other == 1]
    print(f"\n{len(rest)} linked claims that are not class claims; random {min(n_show, len(rest))} to read:")
    for _, r in rest.sample(min(n_show, len(rest)), random_state=seed).iterrows():
        print(f"   [{r.writer.split('/')[-1][:14]:14s} {r.kg:8s}] {r.claim}")


if __name__ == "__main__":
    if "--knowledge" in sys.argv:
        sys.argv.remove("--knowledge")
        ap = argparse.ArgumentParser()
        ap.add_argument("--config", default="experiments/config.json")
        ap.add_argument("--verifier", default="claude-haiku-5-5")
        a = ap.parse_args()
        knowledge_covariate(a.config, a.verifier)
    elif "--linked" in sys.argv:
        sys.argv.remove("--linked")
        ap = argparse.ArgumentParser()
        ap.add_argument("--config", default="experiments/config.json")
        ap.add_argument("--verifier", default="claude-haiku-5-5")
        a = ap.parse_args()
        linked_split(a.config, a.verifier)
    elif "--memory" in sys.argv:
        sys.argv.remove("--memory")
        ap = argparse.ArgumentParser()
        ap.add_argument("--config", default="experiments/config.json")
        ap.add_argument("--verifier", default="claude-haiku-5-5")
        a = ap.parse_args()
        memory_by_band(a.config, a.verifier)
    else:
        main()
