"""Experiment runner for the ESWC study. All steps resume where they stopped.

  prepare   selections (one per KG x seed x selector), renamed copies, synthetic benchmarks
            -> needs SPARQL only.            python experiments/run_grid.py prepare
  generate  narratives for ONE writer          python experiments/run_grid.py generate --writer hf:Qwen/Qwen2.5-7B-Instruct
            -> GPU for hf: writers, API for Claude; no auditing here
  audit     Claude verifier + full-graph lookup on generated narratives, in parallel
                                               python experiments/run_grid.py audit --workers 4
  synth     audit the label-known benchmark    python experiments/run_grid.py synth [--paraphraser hf:...]
  swapcheck mark relation swaps whose swapped relation could state the same fact as the true one
            (near-synonyms such as employer/affiliation), so they can be excluded from the gold set:
            python experiments/run_grid.py swapcheck --judge hf:Qwen/Qwen2.5-7B-Instruct

Generation and auditing are separate so the GPU job never waits for SPARQL or the
API, and narratives can be re-audited (e.g. --no-confirm ablation) without regenerating.
Layout under <out>/ (default exp/):
  selections/<kg>/<key>/<selector>.json        selections/<kg>/<key>/renamed.json
  synth/<kg>/<key>.json                        manifest.json
  gen/<writer>/<kg>/<key>/<condition>.json     audit/<verifier>/<tag>/<writer>/<kg>/<key>/<condition>.json
  synth_audit/<verifier>/<variant>/<kg>/<key>.json

--verifier picks the model that audits (Claude, or openrouter:<model>) (default KGN_VERIFIER_MODEL or claude-sonnet-5);
each verifier gets its own folders, so verifiers can be compared on the same narratives.
"""
from __future__ import annotations

import argparse
import os
import hashlib
import json
import logging
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dataclasses  # noqa: E402

import kgnarr.config as kconfig  # noqa: E402
from kgnarr import kg, pipeline, synth  # noqa: E402
from kgnarr.config import SETTINGS, set_api_key  # noqa: E402
from kgnarr.controls import identity_leaks, rename_selection  # noqa: E402
from kgnarr.generate import generate  # noqa: E402
from kgnarr.sources import get_source  # noqa: E402
from kgnarr.verify import attach_segments, metrics  # noqa: E402

log = logging.getLogger("grid")


# ---------------------------------------------------------------- helpers

def set_verifier(model: str):
    """Use `model` as the verifier in every kgnarr module (SETTINGS is frozen and imported by name)."""
    global SETTINGS
    new = dataclasses.replace(kconfig.SETTINGS, verifier_model=model)
    for name, mod in list(sys.modules.items()):
        if (name == "kgnarr" or name.startswith("kgnarr.")) and hasattr(mod, "SETTINGS"):
            mod.SETTINGS = new
    SETTINGS = new


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")[:80]


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def save_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


def read_seeds(path: Path) -> list[dict]:
    rows, header = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if header is None and parts[0] == "title":
            header = parts
            continue
        header = header or ["title", "qid", "type", "band", "sitelinks"]
        rows.append(dict(zip(header, parts)))
    return rows


def seed_key(seed: dict) -> str:
    return slug(seed["title"])


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------- prepare

def cmd_prepare(cfg, args):
    out = Path(cfg["out"])
    seeds = read_seeds(Path(cfg["seeds"]))
    log_path = out / "prepare_log.jsonl"
    out.mkdir(parents=True, exist_ok=True)
    for kgname in cfg["kgs"]:
        source = get_source(kgname)
        for seed in seeds:
            key = seed_key(seed)
            base = out / "selections" / kgname / key
            for selector in cfg["selectors"]:
                p = base / f"{selector}.json"
                if p.exists():
                    continue
                try:
                    sel = pipeline.build_selection(kgname, seed["title"], cfg["hops"], selector,
                                                   cfg["budget"], cfg["per_relation"],
                                                   cfg.get("literal_slots", 0))
                    sel["seed_meta"] = seed
                    save_json(p, sel)
                    print(f"{kgname}:{key}:{selector}  {len(sel['triples'])} triples, "
                          f"{len(sel['derived'])} derived", flush=True)
                except Exception as exc:  # recorded, not hidden
                    _log(log_path, {"step": "selection", "kg": kgname, "key": key, "selector": selector,
                                    "error": f"{type(exc).__name__}: {exc}"})
                    print(f"{kgname}:{key}:{selector}  FAILED: {exc}", flush=True)
                    break
            ctrl = base / f"{cfg['control_selector']}.json"
            if ctrl.exists() and not (base / "renamed.json").exists():
                save_json(base / "renamed.json", rename_selection(load_json(ctrl)))
            sp = out / "synth" / kgname / f"{key}.json"
            if ctrl.exists() and not sp.exists():
                try:
                    sel = load_json(ctrl)
                    cand = kg.get_candidate(source, sel["seed"]["uri"], sel["hops"])
                    save_json(sp, synth.build(sel, cand, source))
                except Exception as exc:
                    _log(log_path, {"step": "synth", "kg": kgname, "key": key, "error": f"{type(exc).__name__}: {exc}"})
    _write_manifest(out, cfg)


def _write_manifest(out: Path, cfg):
    files = sorted(p for p in (out / "selections").rglob("*.json")) + sorted((out / "synth").rglob("*.json"))
    code = {str(p.relative_to(Path(__file__).resolve().parent.parent)): sha256(p)
            for p in sorted((Path(__file__).resolve().parent.parent / "kgnarr").rglob("*.py"))}
    save_json(out / "manifest.json", {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "config": cfg,
        "files": {str(p.relative_to(out)): sha256(p) for p in files}, "code_sha256": code})
    print(f"manifest: {len(files)} frozen inputs")


def _log(path: Path, rec: dict):
    rec["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def conditions(cfg, base: Path):
    """(condition name, selection file, mode) for one KG x seed."""
    out = []
    for selector in cfg["selectors"]:
        for mode in cfg["modes"]:
            out.append((f"{selector}__{mode}", base / f"{selector}.json", mode))
    ctrl = base / f"{cfg['control_selector']}.json"
    if cfg.get("closed_book"):
        out.append(("closed_book", ctrl, "closed_book"))
    for mode in cfg.get("renamed_modes", []):
        out.append((f"renamed__{mode}", base / "renamed.json", mode))
    return out


# ---------------------------------------------------------------- generate

def cmd_generate(cfg, args):
    out = Path(cfg["out"])
    w = slug(args.writer)
    n_ok = n_fail = n_skip = 0
    for kgname in cfg["kgs"]:
        for base in sorted((out / "selections" / kgname).glob("*")):
            for cond, selp, mode in conditions(cfg, base):
                if not selp.exists():
                    continue
                p = out / "gen" / w / kgname / base.name / f"{cond}.json"
                if p.exists():
                    prev = load_json(p)
                    if prev.get("status") == "ok" or not args.retry_failed:
                        n_skip += 1
                        continue
                sel = load_json(selp)
                triples = [] if mode == "closed_book" else sel["triples"]
                t0 = time.time()
                try:
                    narrative, usage = generate(sel["seed"]["label"], triples, mode, cfg["sentences"],
                                                writer=args.writer)
                    rec = {"status": "ok", "narrative": narrative, "usage": usage}
                    n_ok += 1
                except Exception as exc:  # format failures are data
                    rec = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                    n_fail += 1
                rec.update({"writer": args.writer, "kg": kgname, "key": base.name, "condition": cond,
                            "mode": mode, "selection_file": str(selp.relative_to(out)),
                            "seconds": round(time.time() - t0, 1),
                            "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
                save_json(p, rec)
                print(f"{w} {kgname}:{base.name}:{cond} {rec['status']} ({rec['seconds']} s)", flush=True)
    print(f"done: {n_ok} ok, {n_fail} failed, {n_skip} already there")


# ---------------------------------------------------------------- audit

def _audit_one(out: Path, gp: Path, ap: Path, confirm: bool):
    g = load_json(gp)
    sel = load_json(out / g["selection_file"])
    rec = {k: g[k] for k in ("writer", "kg", "key", "condition", "mode", "selection_file")}
    rec["seed_meta"] = sel.get("seed_meta")
    rec["popularity"] = sel.get("popularity")
    if g["status"] != "ok":
        rec.update(status="generation_failed", error=g.get("error"))
        save_json(ap, rec)
        return rec["status"]
    narrative = g["narrative"]
    triples = [] if g["mode"] == "closed_book" else sel["triples"]
    renamed = "renamed" in sel
    claims, usage = pipeline.audit(sel, narrative, triples, oracle=not renamed, confirm=confirm)
    attach_segments(narrative["sentences"], claims)
    rec.update(status="ok", confirm=confirm, verifier_model=SETTINGS.verifier_model,
               sentences=[dict(s, index=i) for i, s in enumerate(narrative["sentences"])],
               claims=claims, metrics=metrics(claims, len(triples)), audit_usage=usage,
               n_triples=len(triples), n_derived=len(sel.get("derived", [])))
    if renamed:
        rec["identity_leaks"] = identity_leaks({"sentences": rec["sentences"]}, sel["renamed"], sel)
    save_json(ap, rec)
    return "ok"


def cmd_audit(cfg, args):
    out = Path(cfg["out"])
    tag = "confirm" if not args.no_confirm else "noconfirm"
    vdir = out / "audit" / slug(SETTINGS.verifier_model) / tag
    jobs = []
    for gp in sorted((out / "gen").rglob("*.json")):
        rel = gp.relative_to(out / "gen")
        if args.writer and rel.parts[0] != slug(args.writer):
            continue
        if args.conditions and gp.stem not in args.conditions.split(","):
            continue
        ap = vdir / rel
        if ap.exists() and load_json(ap).get("status") in ("ok", "generation_failed"):
            continue
        jobs.append((gp, ap))
    print(f"{len(jobs)} narratives to audit (verifier {SETTINGS.verifier_model}, {tag})")
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_audit_one, out, gp, ap, not args.no_confirm): gp for gp, ap in jobs}
        for f in as_completed(futs):
            done += 1
            try:
                st = f.result()
            except Exception as exc:
                st = f"ERROR {type(exc).__name__}: {exc}"
                _log(out / "audit_errors.jsonl", {"file": str(futs[f]), "error": st,
                                                    "trace": traceback.format_exc()[-2000:]})
            print(f"[{done}/{len(jobs)}] {futs[f].relative_to(out)}: {st}", flush=True)


# ---------------------------------------------------------------- synthetic benchmark

def cmd_synth(cfg, args):
    out = Path(cfg["out"])
    variant = "template" if not args.paraphraser else "para_" + slug(args.paraphraser)
    if args.no_confirm:
        variant += "+noconfirm"
    if args.no_lookup:
        variant += "+nolookup"  # baseline: a judge that sees only S (and D), no full-graph lookup  # own folder: otherwise the confirmed results count as done and are skipped
    jobs = []
    for sp in sorted((out / "synth").rglob("*.json")):
        kgname, key = sp.parent.name, sp.stem
        dst = out / "synth_audit" / slug(SETTINGS.verifier_model) / variant / kgname / f"{key}.json"
        if not dst.exists():
            jobs.append((sp, dst, kgname, key))
    print(f"{len(jobs)} benchmark documents to audit (verifier {SETTINGS.verifier_model}, {variant})")

    def one(sp, dst, kgname, key):
        bench = load_json(sp)
        if args.paraphraser:
            pp = out / "synth_para" / slug(args.paraphraser) / kgname / f"{key}.json"
            if pp.exists():
                bench = load_json(pp)
            else:
                bench = synth.paraphrase(bench, args.paraphraser)
                save_json(pp, bench)
        sel = load_json(out / "selections" / kgname / key / f"{cfg['control_selector']}.json")
        claims, usage = pipeline.audit(sel, synth.as_narrative(bench), sel["triples"],
                                       oracle=not args.no_lookup, confirm=not args.no_confirm)
        save_json(dst, {"kg": kgname, "key": key, "variant": variant, "confirm": not args.no_confirm,
                        "verifier_model": SETTINGS.verifier_model,
                        "items": bench["items"], "claims": claims, "scores": synth.score(bench, claims),
                        "usage": usage})
        return "ok"

    # local paraphrasers use the GPU: keep them sequential
    workers = 1 if (args.paraphraser or "").startswith("hf:") else args.workers
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(one, *j): j for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                st = f.result()
            except Exception as exc:
                st = f"ERROR {type(exc).__name__}: {exc}"
                _log(out / "synth_errors.jsonl", {"job": str(futs[f][0]), "error": st})
            print(f"[{i}/{len(jobs)}] {futs[f][2]}:{futs[f][3]} {st}", flush=True)


# ---------------------------------------------------------------- CLI

SWAP_SYSTEM = """You compare two relations between the same subject and object in a knowledge graph.
For each pair, say whether relation B could reasonably be read as stating the same fact as relation A,
or a fact that A implies for these two entities (near-synonyms, a broader relation, or the same fact
seen from another angle). Examples that count as compatible: employer / affiliation; capital /
headquarters; league / location (for a sports season); country / country of citizenship; language
used / writing language; birth place / country (for a person born in a country). Examples that do not:
birth place / death place; director / producer; spouse / child; author / publisher."""
SWAP_SPEC = 'Return only a JSON object: {"compatible": [true or false, ...]}, one value per pair, in order.'


def cmd_swapcheck(cfg, args):
    """Generator-side filter for relation-swap gold items, by a model from another family than the
    verifier. Results go to their own folder; the frozen benchmark files are not modified."""
    from kgnarr.llm import call_json
    out = Path(cfg["out"])
    judge = args.judge
    done = 0
    for sp in sorted((out / "synth").rglob("*.json")):
        kgname, key = sp.parent.name, sp.stem
        dst = out / "synth_swapcheck" / slug(judge) / kgname / f"{key}.json"
        if dst.exists():
            continue
        bench = load_json(sp)
        sel = load_json(out / "selections" / kgname / key / f"{cfg['control_selector']}.json")
        derived_pairs = {frozenset((d["s"], d["o"])) for d in sel.get("derived", [])}
        by_tid = {t["tid"]: t for t in sel["triples"]}
        swaps = [it for it in bench["items"] if it.get("kind") == "relation swap"]
        result, ask = {}, []
        for it in swaps:
            t = by_tid.get(it["basis"][0], {})
            if t.get("s") == t.get("o") or frozenset((t.get("s"), t.get("o"))) in derived_pairs:
                result[it["index"]] = {"compatible": True, "why": "self-loop or rule-linked pair"}
            else:
                ask.append(it)
        if ask:
            def swapped(it):
                if it.get("swap_relation"):
                    return it["swap_relation"]
                t = by_tid[it["basis"][0]]
                tail = f' of {t["s_label"]} is {t["o_label"]}.'
                txt = it["text"]
                return txt[4:-len(tail)] if txt.startswith("The ") and txt.endswith(tail) else txt

            lines = [f'{i + 1}. subject: {by_tid[it["basis"][0]]["s_label"]}; object: {by_tid[it["basis"][0]]["o_label"]}; '
                     f'A: {it["true_relation"]}; B: {swapped(it)}'
                     for i, it in enumerate(ask)]
            try:
                ans, _ = call_json(judge, SWAP_SYSTEM, "\n".join(lines), SWAP_SPEC, max_tokens=256)
                vals = ans.get("compatible") if isinstance(ans.get("compatible"), list) else []
            except Exception as exc:
                print(f"{kgname}/{key}: judge failed ({exc}); left unmarked")
                continue
            for it, v in zip(ask, vals + [None] * (len(ask) - len(vals))):
                result[it["index"]] = {"compatible": bool(v) if v is not None else None, "why": "judge"}
        save_json(dst, {"judge": judge, "kg": kgname, "key": key, "swaps": {str(k): v for k, v in result.items()}})
        done += 1
    print(f"swapcheck: {done} benchmark documents marked by {judge}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "generate", "audit", "synth", "swapcheck"])
    ap.add_argument("--config", default="experiments/config.json")
    ap.add_argument("--key-file", help="Anthropic API key file (Claude writer and verifier)")
    ap.add_argument("--writer", help="generate: claude-... or hf:<repo>; audit: restrict to one writer")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--no-confirm", action="store_true", help="ablation: keep raw full-graph hits")
    ap.add_argument("--paraphraser", help="synth: writer that paraphrases the template sentences")
    ap.add_argument("--judge", default="hf:Qwen/Qwen2.5-7B-Instruct", help="swapcheck: model that marks compatible swaps")
    ap.add_argument("--conditions", help="audit: only these conditions, comma-separated "
                                         "(e.g. connected-diverse__graph_only,renamed__graph_only)")
    ap.add_argument("--no-lookup", action="store_true",
                    help="synth: baseline without the full-graph lookup (unsupported claims stay unchecked)")
    ap.add_argument("--openrouter-key-file", help="file with an OpenRouter API key (writers openrouter:<model>)")
    ap.add_argument("--verifier", help="audit/synth: Claude model that audits, e.g. claude-haiku-5-5")
    args = ap.parse_args()
    if args.verifier:
        set_verifier(args.verifier)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    if args.key_file:
        set_api_key(Path(args.key_file).expanduser().read_text(encoding="utf-8"))
    if args.openrouter_key_file:
        os.environ["OPENROUTER_API_KEY"] = Path(args.openrouter_key_file).expanduser().read_text(encoding="utf-8").strip()
    cfg = load_json(Path(args.config))
    if args.cmd == "generate" and not args.writer:
        ap.error("generate needs --writer")
    {"prepare": cmd_prepare, "generate": cmd_generate, "audit": cmd_audit, "synth": cmd_synth,
     "swapcheck": cmd_swapcheck}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
