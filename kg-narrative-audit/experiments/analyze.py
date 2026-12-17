"""Analysis of the audited grid and the label-known benchmark.

    python experiments/analyze.py [--tag confirm] [--boot 2000]

Writes <out>/analysis/: claims.csv, narratives.csv, synth_rows.csv, summary.md,
tables.tex, models.txt. Rates are ratios of sums over narratives (claim-weighted);
95% intervals come from a cluster bootstrap over seed entities, because claims and
narratives of the same entity are not independent. Claim-level logistic models
(GEE, exchangeable correlation within seed entity) give adjusted odds ratios.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

UNSUP = {"leakage", "not_in_kg", "unchecked", "vague"}
GROUNDED = {"supported", "derived", "entailed"}


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def wilson(k, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ---------------------------------------------------------------- loading

def verifiers(out: Path) -> list[str]:
    return sorted(p.name for p in (out / "audit").glob("*") if p.is_dir())


def load_grid(out: Path, tag: str, cfg: dict, verifier: str):
    claim_rows, narr_rows = [], []
    for p in sorted((out / "audit" / verifier / tag).rglob("*.json")):
        r = load_json(p)
        meta = r.get("seed_meta") or {}
        cond = r["condition"]
        selector, _, mode = cond.partition("__") if "__" in cond else (cond, "", r["mode"])
        base = {"writer": r["writer"], "kg": r["kg"], "key": r["key"], "condition": cond,
                "selector": selector, "mode": r["mode"], "type": meta.get("type"), "band": meta.get("band"),
                "sitelinks": float(meta.get("sitelinks") or "nan"),
                "family": ("renamed" if cond.startswith("renamed") else
                           "closed_book" if cond == "closed_book" else "main")}
        if r["status"] != "ok":
            narr_rows.append(dict(base, status=r["status"]))
            continue
        factual = [c for c in r["claims"] if c["label"] != "glue"]
        cnt = {k: sum(c["label"] == k for c in r["claims"]) for k in
               ("supported", "derived", "entailed", "glue", "leakage", "not_in_kg", "unchecked", "vague")}
        m = r["metrics"]
        narr_rows.append(dict(base, status="ok", n_claims=len(r["claims"]), n_factual=len(factual),
                              n_sentences=len(r["sentences"]), **{f"n_{k}": v for k, v in cnt.items()},
                              n_unsup=sum(cnt[k] for k in UNSUP),
                              coverage=m.get("triple_coverage"),
                              identity_leaks=(sum(1 for h in r.get("identity_leaks") or []
                                                  if h.get("kind", "recognised") == "recognised")
                                              if base["family"] == "renamed" else None),
                              raw_leakage=sum(1 for c in r["claims"] if (c.get("oracle") or {}).get("raw_status") == "leakage"),
                              n_linked=sum(1 for c in r["claims"] if c["label"] == "not_in_kg"
                                           and (c.get("oracle") or {}).get("raw_status") == "leakage")))
        for c in factual:
            o = c.get("oracle") or {}
            claim_rows.append(dict(base, label=c["label"], verifier_label=c["verifier_label"],
                                   unsup=int(c["label"] in UNSUP), leakage=int(c["label"] == "leakage"),
                                   not_in_kg=int(c["label"] == "not_in_kg"),
                                   linked_wrong_relation=int(c["label"] == "not_in_kg" and o.get("raw_status") == "leakage"),
                                   unchecked=int(c["label"] == "unchecked"),
                                   vague=int(c["label"] == "vague"),
                                   raw_status=o.get("raw_status") or o.get("status"),
                                   resolved_by=o.get("resolved_by"), claim=c["claim"]))
    return pd.DataFrame(claim_rows), pd.DataFrame(narr_rows)


def load_swapcheck(out: Path) -> dict:
    """(kg, key, index) -> compatible flag, from the first judge folder found."""
    marks = {}
    for p in sorted((out / "synth_swapcheck").rglob("*.json")):
        r = load_json(p)
        for k, v in r["swaps"].items():
            marks.setdefault((r["kg"], r["key"], int(k)), v.get("compatible"))
    return marks


def load_synth(out: Path):
    rows = []
    marks = load_swapcheck(out)
    for p in sorted((out / "synth_audit").rglob("*.json")):
        r = load_json(p)
        ver = r.get("verifier_model") or p.relative_to(out / "synth_audit").parts[0]
        for s in r["scores"]:
            rows.append(dict(s, verifier=ver, variant=r["variant"], kg=r["kg"], key=r["key"],
                             confirm=r.get("confirm", True),
                             swap_compatible=marks.get((r["kg"], r["key"], s["index"]))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- statistics

def ratio_boot(df: pd.DataFrame, num: str, den: str, boot: int, rng: np.random.Generator):
    """sum(num)/sum(den) with a cluster bootstrap over seed keys."""
    if df.empty or df[den].sum() == 0:
        return math.nan, math.nan, math.nan
    g = df.groupby("key")[[num, den]].sum()
    point = g[num].sum() / g[den].sum()
    keys = g.index.to_numpy()
    nums, dens = g[num].to_numpy(), g[den].to_numpy()
    est = []
    for _ in range(boot):
        idx = rng.integers(0, len(keys), len(keys))
        d = dens[idx].sum()
        if d > 0:
            est.append(nums[idx].sum() / d)
    lo, hi = np.percentile(est, [2.5, 97.5]) if est else (math.nan, math.nan)
    return point, lo, hi


def fmt(p, lo, hi):
    return "n/a" if math.isnan(p) else f"{100 * p:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def table(narr: pd.DataFrame, by: list[str], boot: int, rng, extra_filter=None) -> pd.DataFrame:
    ok = narr[narr.status == "ok"].copy()
    if extra_filter is not None:
        ok = ok[extra_filter(ok)]
    ok["n_lookup"] = ok["n_leakage"] + ok["n_not_in_kg"]
    rows = []
    for keys, g in ok.groupby(by, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(by, keys))
        row["narratives"] = len(g)
        row["claims"] = int(g["n_factual"].sum())
        row["unsupported %"] = fmt(*ratio_boot(g, "n_unsup", "n_factual", boot, rng))
        row["leaked %"] = fmt(*ratio_boot(g, "n_leakage", "n_factual", boot, rng))
        row["not in KG %"] = fmt(*ratio_boot(g, "n_not_in_kg", "n_factual", boot, rng))
        row["of which linked, other relation %"] = fmt(*ratio_boot(g, "n_linked", "n_not_in_kg", boot, rng))
        row["vague %"] = fmt(*ratio_boot(g, "n_vague", "n_factual", boot, rng))
        row["unchecked % of unsup."] = fmt(*ratio_boot(g, "n_unchecked", "n_unsup", boot, rng))
        row["leaked % of looked-up"] = fmt(*ratio_boot(g, "n_leakage", "n_lookup", boot, rng))
        row["rule-derived %"] = fmt(*ratio_boot(g, "n_derived", "n_factual", boot, rng))
        rows.append(row)
    return pd.DataFrame(rows)


MIN_CLUSTERS = 10  # GEE sandwich errors are unreliable with fewer seed clusters


def _exp(x: float) -> float:
    return math.exp(max(-50.0, min(50.0, x)))


def gee(claims: pd.DataFrame, formula: str, outcome: str) -> str:
    import warnings
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
    except ImportError:
        return "statsmodels not installed: pip install statsmodels\n"
    d = claims.dropna(subset=["band"]).copy()
    if d[outcome].nunique() < 2:
        return f"{outcome}: no variation, model skipped\n"
    if d["key"].nunique() < MIN_CLUSTERS:
        return (f"{outcome} ~ {formula}: skipped, only {d['key'].nunique()} seed clusters "
                f"(need {MIN_CLUSTERS}; run the full grid)\n")
    # drop factors with a single level in this subset (e.g. one writer)
    terms = [t.strip() for t in formula.split("+")]
    keep = []
    for t in terms:
        mm = re.fullmatch(r"C\((\w+)\)", t)
        col = mm.group(1) if mm else None
        if col and d[col].nunique() < 2:
            continue
        keep.append(t)
    if not keep:
        return f"{outcome}: no varying predictors, model skipped\n"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            m = smf.gee(f"{outcome} ~ {' + '.join(keep)}", groups="key", data=d,
                        family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        except Exception as exc:
            return f"{outcome}: model failed ({exc})\n"
    note = "  [WARNING: did not converge or separated; do not report]" if any(
        "converge" in str(w.message) or "overflow" in str(w.message) for w in caught) else ""
    ci = m.conf_int()
    lines = [f"GEE logistic, outcome = {outcome}, {len(d)} claims, {d['key'].nunique()} seed clusters{note}",
             f"{'term':45s} {'OR':>7s} {'95% CI':>17s} {'p':>8s}"]
    for term in m.params.index:
        lines.append(f"{term:45s} {_exp(m.params[term]):7.2f} "
                     f"[{_exp(ci.loc[term, 0]):6.2f}, {_exp(ci.loc[term, 1]):6.2f}] {m.pvalues[term]:8.3g}")
    return "\n".join(lines) + "\n"


def synth_summary(srows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (verifier, variant, confirm), g in srows.groupby(["verifier", "variant", "confirm"]):
        g_all = g
        if "swap_compatible" in g:  # near-synonym swaps have no reliable gold label
            g = g[~((g.kind == "relation swap") & (g.swap_compatible == True))]  # noqa: E712
        gu = g[g.gold.isin(["leakage", "fabrication", "partial"])]
        gs = g[g.gold.isin(["dir", "rule"])]
        tp = int(gu.pred_unsup.sum())
        fp = int(gs.pred_unsup.sum())

        def rate(mask_df, cond):
            k, n = int(cond(mask_df).sum()), len(mask_df)
            lo, hi = wilson(k, n)
            return f"{k}/{n} = {100 * k / n:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]" if n else "n/a"

        out.append({
            "verifier": verifier, "variant": variant, "confirm": confirm, "sentences": len(g),
            "unsup recall": rate(gu, lambda d: d.pred_unsup),
            "unsup precision": (f"{tp}/{tp + fp} = {100 * tp / (tp + fp):.1f}" if tp + fp else "n/a"),
            "dir -> grounded": rate(g[g.gold == "dir"], lambda d: d.pred.isin(["grounded", "rule"])),
            "rule -> rule": rate(g[g.gold == "rule"], lambda d: d.pred == "rule"),
            "leakage -> leakage": rate(g[g.gold == "leakage"], lambda d: d.pred == "leakage"),
            "fabrication -> not in KG": rate(g[g.gold == "fabrication"], lambda d: d.pred == "not_in_kg"),
            "fabrication -> leakage (false)": rate(g[g.gold == "fabrication"], lambda d: d.pred == "leakage"),
            "relation swap -> not in KG": rate(g_all[g_all.kind == "relation swap"], lambda d: d.pred == "not_in_kg"),
            "relation swap -> grounded/leakage (false)": rate(g_all[g_all.kind == "relation swap"],
                                                              lambda d: d.pred.isin(["grounded", "rule", "leakage"])),
            "incompatible swap -> not in KG": rate(g[(g.kind == "relation swap") & (g.swap_compatible == False)],  # noqa: E712
                                                   lambda d: d.pred == "not_in_kg"),
            "swaps judged compatible (excluded above)": rate(g_all[g_all.kind == "relation swap"],
                                                             lambda d: d.swap_compatible == True),  # noqa: E712
            "partial -> unsupported": rate(g[g.gold == "partial"], lambda d: d.pred_unsup),
            "glue flagged as glue": rate(g[g.gold == "glue"], lambda d: d.glue_flagged & ~d.pred_unsup),
            "unchecked among gold unsup.": rate(gu, lambda d: d.pred == "unchecked"),
            "vague among gold unsup.": rate(gu, lambda d: d.pred == "vague"),
            "sentence missing": rate(g, lambda d: d.pred == "missing"),
        })
    return pd.DataFrame(out)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="experiments/config.json")
    ap.add_argument("--tag", default="confirm")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--rng", type=int, default=7)
    ap.add_argument("--verifier", help="which verifier's audits to tabulate (e.g. claude-haiku-5-5); "
                                       "the benchmark tables always compare all verifiers")
    args = ap.parse_args()
    cfg = load_json(args.config)
    out = Path(cfg["out"])
    have = verifiers(out)
    if args.verifier:
        vname = re.sub(r"[^A-Za-z0-9._-]+", "_", args.verifier).strip("_")[:80]
    elif len(have) <= 1:
        vname = have[0] if have else ""
    else:
        sys.exit(f"several verifiers audited the narratives ({', '.join(have)}); pick one with --verifier")
    dst = out / "analysis"
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.rng)

    claims, narr = load_grid(out, args.tag, cfg, vname) if vname else (pd.DataFrame(), pd.DataFrame())
    srows = load_synth(out)
    if not narr.empty:
        claims.to_csv(dst / "claims.csv", index=False)
        narr.to_csv(dst / "narratives.csv", index=False)
    if not srows.empty:
        srows.to_csv(dst / "synth_rows.csv", index=False)

    md, tex = [], []
    if vname:
        md.append(f"Narrative tables: verifier `{vname}`, audit `{args.tag}`.\n")

    def add(title, df):
        if df is None or df.empty:
            return
        md.append(f"## {title}\n\n" + df.to_markdown(index=False) + "\n")
        tex.append(f"% {title}\n" + df.to_latex(index=False, escape=True) + "\n")

    if not srows.empty:
        add("Audit validity on the label-known benchmark (sentence level, Wilson 95% CI)", synth_summary(srows))
        for (ver, variant), g in srows[srows.confirm].groupby(["verifier", "variant"]):
            add(f"Benchmark confusion, {ver}, {variant} (gold x predicted)",
                pd.crosstab(g.gold, g.pred).reset_index())

    if not narr.empty:
        fails = narr.groupby("writer").agg(narratives=("status", "size"),
                                           generation_failed=("status", lambda s: int((s == "generation_failed").sum())))
        add("Generation failures (invalid output format)", fails.reset_index())
        main_ = lambda d: d.family == "main"
        add("RQ1/RQ3: writer x prompt (all selectors)", table(narr, ["writer", "mode"], args.boot, rng, main_))
        add("RQ2: selector x prompt (all writers)", table(narr, ["selector", "mode"], args.boot, rng, main_))
        add("RQ4: popularity band x writer (graph-only)",
            table(narr, ["band", "writer"], args.boot, rng, lambda d: main_(d) & (d["mode"] == "graph_only")))
        add("Knowledge graph x writer (graph-only)",
            table(narr, ["kg", "writer"], args.boot, rng, lambda d: main_(d) & (d["mode"] == "graph_only")))
        ctrl = cfg["control_selector"]
        add("Controls: closed-book and renamed entities vs the same selection",
            table(narr, ["writer", "condition"], args.boot, rng,
                  lambda d: d.condition.isin(["closed_book"] + [f"renamed__{m}" for m in cfg.get("renamed_modes", [])]
                                             + [f"{ctrl}__{m}" for m in cfg.get("renamed_modes", [])])))
        ren = narr[(narr.family == "renamed") & (narr.status == "ok")]
        if not ren.empty:
            add("Renamed control: narratives naming a real entity",
                ren.groupby("writer").agg(narratives=("key", "size"),
                                          with_identity_leak=("identity_leaks", lambda s: int((s > 0).sum()))).reset_index())
        mc = claims[claims.family == "main"]
        models = gee(mc, "C(writer) + C(mode) + C(selector) + C(band) + C(kg)", "unsup")
        looked = mc[mc.label.isin(["leakage", "not_in_kg"])]
        models += "\n" + gee(looked, "C(writer) + C(mode) + C(band) + C(kg)", "leakage")
        models += "\n" + gee(mc[mc["mode"] == "graph_only"], "C(writer) + C(selector) + np.log1p(sitelinks) + C(kg)", "leakage")
        # robustness: entity type as a covariate (bands are crossed with types by design)
        models += "\n" + gee(mc, "C(writer) + C(mode) + C(selector) + C(band) + C(kg) + C(type)", "unsup")
        models += "\n" + gee(mc, "C(writer) + C(mode) + C(selector) + np.log1p(sitelinks) + C(kg) + C(type)", "unsup")
        # does the grounding instruction help both writers equally?
        models += "\n" + gee(mc, "C(writer) * C(mode) + C(band) + C(kg) + C(type)", "unsup")
        # renamed control: real vs fictional names on the same selection, per writer
        ctrl = cfg.get("control_selector")
        pair = claims[claims.condition.isin([f"{ctrl}__graph_only", "renamed__graph_only"])].copy()
        if not pair.empty:
            pair["renamed"] = (pair.condition == "renamed__graph_only").astype(int)
            models += "\n" + gee(pair, "C(writer) * renamed + C(kg) + C(type)", "unsup")
        (dst / "models.txt").write_text(models, encoding="utf-8")
        md.append("## Claim-level models\n\n```\n" + models + "```\n")

    (dst / "summary.md").write_text("\n".join(md) or "No results yet.\n", encoding="utf-8")
    (dst / "tables.tex").write_text("\n".join(tex), encoding="utf-8")
    print((dst / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    sys.exit(main())
