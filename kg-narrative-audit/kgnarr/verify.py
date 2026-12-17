"""Claim-level audit of a narrative against its input subgraph.

Step 1 (model): a verifier call splits sentences into atomic claims and labels
    each against the INPUT triples and the rule-derived triples.
Step 2 (rules): a claim the verifier grounds on at least one derived triple (D..)
    is labelled "derived": its support was computed by the reasoner, not judged.
Step 3 (graph): each unsupported claim is looked up in the FULL KG:
    direct link or 2-step path found      -> leakage   (true, but not supplied)
    looked up, not found                  -> not_in_kg (fabrication OR a KG gap)
    could not be looked up                -> unchecked
    nothing checkable (evaluative/vague)  -> vague     (no object or value a KG could hold)
    lookup finds a supplied/derived fact  -> relabelled (the verifier was wrong)
"""
from __future__ import annotations

import logging
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait

from .config import SETTINGS
from .generate import serialize
from .kg import humanize_predicate, humanize_resource
from .llm import call_tool
from .reasoner import expand_to_triples
from .sparql import SparqlError, fast_lookups

log = logging.getLogger("kgnarr")

LABELS = {
    "supported": "Stated in graph",
    "derived": "Derived by rules",
    "entailed": "Judged to follow",
    "glue": "Narrative glue",
    "leakage": "Leaked from memory",
    "not_in_kg": "Not found in KG",
    "unchecked": "Unsupported, unchecked",
    "vague": "Unsupported, not checkable",
}
GROUNDED = ("supported", "derived", "entailed")

_NULLABLE_STR = {"type": ["string", "null"]}

CLAIMS_TOOL = {
    "name": "record_claims",
    "description": "Record every atomic claim in the narrative with its label.",
    "input_schema": {
        "type": "object",
        "properties": {
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "sentence": {"type": "integer", "description": "0-based sentence index"},
                        "span": {"type": "string", "description": "exact substring of the sentence expressing the claim"},
                        "claim": {"type": "string", "description": "the claim as a short standalone statement"},
                        "label": {"type": "string", "enum": ["supported", "entailed", "glue", "unsupported"]},
                        "evidence": {"type": "array", "items": {"type": "string"}},
                        "kg_subject": _NULLABLE_STR,
                        "kg_object": _NULLABLE_STR,
                        "kg_literal": _NULLABLE_STR,
                    },
                    "required": ["sentence", "span", "claim", "label", "evidence"],
                },
            }
        },
        "required": ["claims"],
    },
}

_SYSTEM = """You audit a generated narrative against the knowledge-graph triples it was given. You judge only against those triples, never against what you know.

You also get derived triples (IDs starting with D), computed from the input triples by fixed rules such as subclass and containment. They count as support.

Split each sentence into atomic claims and label every claim. Atomic means one relation between one subject and one object or value: "X is a male actor" is two claims (X's gender, X's occupation), "born and died in Y" is two claims, and an evaluative word ("notable", "famous", "prominent") goes into a separate claim from the fact it qualifies ("Ruth is a notable work by Gaskell" = "Ruth is a work by Gaskell" + "Ruth is notable").
- supported: stated by a single input triple or a single derived triple.
- entailed: follows from combining two or more triples, where no single derived triple already states it.
- glue: wording that only connects or frames, including an order in time, a cause, or an emphasis that the triples do not state ("later", "because", "notably"). Label it glue, not unsupported.
- unsupported: any other factual content (entity, relation, date, number, role, attribute) that the triples neither state nor entail.

For each claim give `span`, copied exactly from the sentence, and `evidence`, the IDs of the triples that support it. Prefer a matching D triple over reconstructing the same inference from T triples. Evidence is empty for glue and unsupported.

For unsupported claims only, give what is needed to look the fact up in the knowledge graph: `kg_subject` and, if the fact links two entities, `kg_object`, as English Wikipedia titles with underscores (e.g. Theory_of_relativity). If the fact is a value, give `kg_literal` in the shortest form likely to appear in the knowledge graph: a year, a number, or a date as YYYY-MM-DD. Every unsupported claim needs `kg_object` or `kg_literal`. For "X is a Y" claims the class, occupation or genre Y (city, actor, novel) is the `kg_object`. A named thing (a place, person, organisation, language, family name, internet domain such as .cu, award, work) goes in `kg_object` even if you are unsure it is an entity; only bare values go in `kg_literal`. Use null where a field does not apply."""


# ---------------------------------------------------------------- oracle


def _fmt(source, rows):
    uris = sorted({x for r in rows for x in (r[0], r[2]) if x.startswith("http")})
    labels = source.labels(uris) if uris else {}
    plabels = source.predicate_labels(sorted({r[1] for r in rows}))

    def name(x):
        return labels.get(x) or (humanize_resource(x) if x.startswith("http") else x)

    return [f"{name(s)} | {plabels.get(p) or humanize_predicate(p)} | {name(o)}" for s, p, o in rows]


_YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")


def _norm(name: str) -> str:
    return " ".join(str(name).replace("_", " ").split()).casefold()


def _literal_key(lit: str) -> str:
    """Shortest form likely to match a KG value: ISO dates stay, other dates become years."""
    lit = str(lit).strip()
    if re.fullmatch(r"-?\d{4}-\d{2}-\d{2}.*", lit) or re.fullmatch(r"-?\d+(\.\d+)?", lit):
        return lit[:10]
    m = _YEAR.search(lit)
    return m.group(1) if m else lit


class LookupContext:
    """What the full-graph lookup knows before it asks the endpoint.

    label_index: normalised label -> URI, from the extracted neighbourhood
    local: (s, p, o-or-literal-value) facts of the extracted neighbourhood; these
           are real KG facts, so a hit there needs no SPARQL query
    """

    def __init__(self, label_index=None, local=None):
        self.label_index = label_index or {}
        self.local = list(local or [])
        self.by_pair = {}
        self.out = {}
        for s_, p_, o_ in self.local:
            self.by_pair.setdefault((s_, o_), []).append((s_, p_, o_))
            self.out.setdefault(s_, []).append((s_, p_, o_))

    def resolve(self, name, source):
        if not name:
            return None, None
        hit = self.label_index.get(_norm(name))
        if hit:
            return hit, "neighbourhood label"
        uri = source.resolve(name)
        if uri:
            return uri, "title"
        uri = source.resolve_label(str(name).replace("_", " "))
        return (uri, "label") if uri else (None, None)

    def direct(self, a, b):
        return self.by_pair.get((a, b), []) + self.by_pair.get((b, a), [])

    def paths(self, a, b):
        out = []
        for r1 in self.out.get(a, []):
            for r2 in self.by_pair.get((r1[2], b), []):
                if r1[2] not in (a, b):
                    out.append([r1, r2])
        return out[:3]

    def literal(self, a, lit):
        key = _norm(lit)
        return [r for r in self.out.get(a, []) if not str(r[2]).startswith("http") and key in _norm(r[2])]


def oracle_check(claim: dict, source, known: dict, ctx: "LookupContext | None" = None) -> dict:
    """Look an unsupported claim up in the full KG. `known` maps (s, p, o) of
    input and derived triples to their IDs. Hits are candidates only: the
    confirmation step decides whether a found fact actually states the claim."""
    ctx = ctx or LookupContext()
    if source.fixture:
        return {"status": "unchecked", "reason": "not run in offline mode"}
    try:
        with fast_lookups(SETTINGS.oracle_timeout, retries=1):
            return _oracle(claim, source, known, ctx)
    except SparqlError as exc:
        return {"status": "unchecked", "reason": f"lookup failed ({exc})"}
    except ValueError:
        return {"status": "unchecked", "reason": "the claim's entities are not valid KG names"}


def _in_known(rows, known):
    return [r for r in rows if r in known]


_VALUE_LIKE = re.compile(r"-?\d+([.,:/-]\d+)*")
_ARTICLES = {"a", "an", "the"}
_LINKERS = {"of", "and", "de", "del", "la", "le", "von", "van", "&", "y", "for", "in", "on"}


def _checkable(value) -> bool:
    """A value a KG could hold: anything with a digit, a proper name, or at most two words.
    'known for its beautiful beaches', 'a vibrant cultural scene', 'small in size' are not."""
    v = str(value or "").strip()
    if not v:
        return False
    if re.search(r"\d", v):
        return True
    words = [w for w in re.findall(r"[\w.'-]+", v) if w.casefold() not in _ARTICLES]
    if not words:
        return False
    content = [w for w in words if w.casefold() not in _LINKERS]
    if content and all(w[:1].isupper() or w[:1] == "." for w in content):
        return True  # a proper name of any length: "Cathedral of Our Lady of Charity", ".cu"
    return len(words) <= 2  # a short common noun: "writer", "Victorian novelist"


def _guess_object(text, ctx, subj, subj_name=None):
    """Longest neighbourhood label that occurs in the claim text and is not (part of) the subject's
    own name: in "Robert Englund is an actor" the family-name entity "Englund" is not the object."""
    t = " " + _norm(re.sub(r"[^\w\s.'-]", " ", text)) + " "
    own = {_norm(subj_name or "")} | {lab for lab, uri in ctx.label_index.items() if uri == subj}
    own.discard("")
    best = None
    for lab, uri in ctx.label_index.items():
        if uri == subj or len(lab) < 3 or any(lab in o for o in own):
            continue
        if f" {lab} " in t and (best is None or len(lab) > len(best[0])):
            best = (lab, uri)
    return best


def _guess_value(text):
    """The part after the last ' is ' / ' was ' etc.: the claimed value of a 'X's P is V' claim."""
    m = re.search(r"\b(?:is|was|are|were|in|on)\s+(.+?)[.\s]*$", str(text).strip())
    return m.group(1).strip() if m else None


def _check_object(res, subj, obj, how_o, source, known, ctx):
    res = dict(res, object=obj, object_resolved_by=how_o)
    direct = ctx.direct(subj, obj) or source.oracle_direct(subj, obj)
    hit = _in_known(direct, known)
    if hit:
        st = "derived" if known[hit[0]].startswith("D") else "supported"
        return dict(res, status=st, rows=[list(r) for r in hit], ids=[known[r] for r in hit],
                    found=_fmt(source, hit), reason="the fact was in the input; the verifier missed it")
    if direct:
        return dict(res, status="leakage", how="direct link", rows=[list(r) for r in direct],
                    found=_fmt(source, direct))
    paths = ctx.paths(subj, obj) or source.oracle_path(subj, obj)
    for path in paths:
        if all(step in known for step in path):
            return dict(res, status="entailed", how="2-step path in input", ids=[known[x] for x in path],
                        rows=[[list(x) for x in path]], found=["; ".join(_fmt(source, path))],
                        reason="a 2-step path in the input connects them; the verifier missed it")
    if paths:
        return dict(res, status="leakage", how="2-step path", rows=[[list(x) for x in p] for p in paths],
                    found=["; ".join(_fmt(source, p)) for p in paths])
    return dict(res, status="not_in_kg", reason="no direct link or 2-step path between the two entities")


def _check_literal(res, subj, lit, source, known, ctx):
    key = _literal_key(lit)
    found = ctx.literal(subj, key) or source.oracle_literal(subj, key)
    hit = _in_known(found, known)
    if hit:
        return dict(res, status="supported", rows=[list(r) for r in hit], ids=[known[hit[0]]],
                    found=_fmt(source, hit), reason="the value was in the input; the verifier missed it")
    if found:
        return dict(res, status="leakage", how="value", rows=[list(r) for r in found], found=_fmt(source, found))
    return dict(res, status="not_in_kg", reason=f'no value of the subject contains "{key}"')


def _oracle(claim, source, known, ctx):
    """Object first, then value; a name the verifier gave as one kind is retried as the other,
    and a claim with neither gets them from its own text (neighbourhood labels, then the value)."""
    subj, how_s = ctx.resolve(claim.get("kg_subject"), source)
    if not subj:
        return {"status": "unchecked", "reason": "subject not found in the knowledge graph"}
    res = {"subject": subj, "resolved_by": how_s}
    obj_name, lit = claim.get("kg_object"), claim.get("kg_literal")
    if lit and not _checkable(lit):
        lit = None  # a phrase such as "known for energetic live performances" is not a KG value
    guessed = None
    if not obj_name and not lit:
        g = _guess_object(claim.get("claim", ""), ctx, subj, claim.get("kg_subject"))
        if g:
            obj_name, guessed = g[0], "object from claim text"
        else:
            v = _guess_value(claim.get("claim", ""))
            if _checkable(v):
                lit, guessed = v, "value from claim text"
        if guessed:
            res["fallback"] = guessed
    if not obj_name and not lit:
        return dict(res, status="vague",
                    reason="no object or value a knowledge graph could hold (evaluative or vague claim)")
    misses = []
    if obj_name:
        obj, how_o = ctx.resolve(obj_name, source)
        if obj:
            r = _check_object(res, subj, obj, how_o, source, known, ctx)
            if r["status"] != "not_in_kg":
                return r
            misses.append(r)
        try:
            r = _check_literal(dict(res, fallback="object name as value"), subj, obj_name, source, known, ctx)
            if r["status"] != "not_in_kg":
                return r
        except SparqlError:
            pass
        if not obj:
            misses.append(dict(res, status="unchecked", reason="object not found in the knowledge graph"))
    if lit:
        r = _check_literal(res, subj, lit, source, known, ctx)
        if r["status"] != "not_in_kg":
            return r
        misses.insert(0, r)
        if not _VALUE_LIKE.fullmatch(_literal_key(lit)):  # dates/numbers are never entity names
            try:
                obj, how_o = ctx.resolve(lit, source)
                if obj and obj != subj:
                    r = _check_object(dict(res, fallback="value as entity"), subj, obj, how_o, source, known, ctx)
                    if r["status"] != "not_in_kg":
                        return r
            except SparqlError:
                pass  # a failed fallback must not turn a definite not_in_kg into unchecked
    if misses:
        not_in = [m for m in misses if m["status"] == "not_in_kg"]
        return not_in[0] if not_in else misses[0]
    return dict(res, status="unchecked", reason="no object or value to look up")


CONFIRM_TOOL = {
    "name": "record_matches",
    "description": "For each claim, the knowledge-graph fact that states it, if any.",
    "input_schema": {
        "type": "object",
        "properties": {"matches": {"type": "array", "items": {
            "type": "object",
            "properties": {"claim": {"type": "integer"},
                           "fact": {"type": ["integer", "null"],
                                    "description": "index of the fact that states the claim, or null"}},
            "required": ["claim", "fact"]}}},
        "required": ["matches"],
    },
}

_CONFIRM_SYSTEM = """You check claims against facts found in a knowledge graph. For each claim, choose the listed fact that states the same thing: the same entities or value AND the same relation, possibly worded differently. A fact that only connects the same entities through a different relation does not count (e.g. "born in X" is not stated by "died in X" or "studied in X"). A claim with extra factual content that no fact states is not matched ("born in X in 1900" is not stated by "born in X"). Ignore evaluative words that a knowledge graph never records ("notable", "famous", "important"): judge the factual core. A 2-step path states the claim only if the claim is about that path. Answer null when no fact states the claim."""


def confirm_matches(items: list[tuple[int, dict]]) -> tuple[dict, dict]:
    """items: (claim index, claim). Returns {claim index: fact index or None}, usage."""
    lines = []
    for ci, c in items:
        facts = "\n".join(f"    ({k}) {f}" for k, f in enumerate(c["oracle"].get("found", [])))
        lines.append(f"Claim {ci}: {c['claim']}\n  Facts:\n{facts}")
    out, usage = call_tool(SETTINGS.verifier_model, _CONFIRM_SYSTEM, "\n\n".join(lines), CONFIRM_TOOL,
                           max_tokens=2048)
    result = {}
    for m in out.get("matches", []):
        if isinstance(m.get("claim"), int):
            f = m.get("fact")
            result[m["claim"]] = f if isinstance(f, int) else None
    return result, usage


# ---------------------------------------------------------------- verification


def verify(narrative: dict, triples: list[dict], derived: list[dict], source, nodes: dict,
           ctx: "LookupContext | None" = None, oracle: bool = True, confirm: bool = True) -> tuple[list, dict]:
    """oracle=False skips the full-graph lookup (renamed-entity control);
    confirm=False keeps raw lookup hits (ablation of the confirmation step)."""
    sentences = narrative["sentences"]
    if not triples:
        derived = []  # closed-book: nothing to derive from
    if SETTINGS.mock_llm:
        raw, usage = _mock(sentences, derived), {"mock": True}
    else:
        numbered = "\n".join(f"[{i}] {s['text']}" for i, s in enumerate(sentences))
        dlines = "\n".join(
            f'{d["did"]}: {d["s_label"]} | {d["p_label"]} | {d["o_label"]}  '
            f'({d["rule"]} rule, from {", ".join(d["from"])})' for d in derived)
        user = (f"Input triples given to the writer:\n{serialize(triples) if triples else '(none)'}\n\n"
                + (f"Derived triples:\n{dlines}\n\n" if dlines else "")
                + f"Narrative sentences:\n{numbered}")
        out, usage = call_tool(SETTINGS.verifier_model, _SYSTEM, user, CLAIMS_TOOL, max_tokens=8192)
        raw = out.get("claims", [])

    derived_by_id = {d["did"]: d for d in derived}
    valid = {t["tid"] for t in triples} | set(derived_by_id)
    known = {(t["s"], t["p"], t["o"]): t["tid"] for t in triples}
    known.update({(d["s"], d["p"], d["o"]): d["did"] for d in derived})
    for t in triples:  # literal values, so value lookups can match the input
        if t["o_kind"] == "literal":
            known[(t["s"], t["p"], nodes.get(t["o"], {}).get("value", t["o_label"]))] = t["tid"]

    claims = []
    for c in raw:
        idx = c.get("sentence")
        if not isinstance(idx, int) or not 0 <= idx < len(sentences):
            continue
        claims.append({
            "index": len(claims), "sentence": idx,
            "span": str(c.get("span") or ""), "claim": str(c.get("claim") or ""),
            "verifier_label": c.get("label", "unsupported"),
            "evidence": [e for e in c.get("evidence", []) if e in valid],
            "kg_subject": c.get("kg_subject"), "kg_object": c.get("kg_object"),
            "kg_literal": c.get("kg_literal"), "oracle": None,
        })

    # Full-graph lookups run in parallel under a total time budget, so one slow
    # endpoint query cannot stall the whole audit.
    pending = [c for c in claims if c["verifier_label"] == "unsupported"]
    if pending and not oracle:
        for c in pending:
            c["oracle"] = {"status": "unchecked", "reason": "no full-graph lookup in this condition"}
        pending = []
    if pending:
        t0 = time.time()
        pool = ThreadPoolExecutor(max_workers=max(1, SETTINGS.oracle_workers))
        futures = {pool.submit(oracle_check, c, source, known, ctx): c for c in pending}
        done, not_done = wait(futures, timeout=SETTINGS.oracle_budget)
        for f in done:
            try:
                futures[f]["oracle"] = f.result()
            except Exception as exc:  # a lookup must never break the audit
                futures[f]["oracle"] = {"status": "unchecked", "reason": f"lookup error ({exc})"}
        for f in not_done:
            futures[f]["oracle"] = {"status": "unchecked",
                                    "reason": f"lookup time limit ({SETTINGS.oracle_budget} s) reached"}
        pool.shutdown(wait=False, cancel_futures=True)
        log.info("full-graph lookups: %d claims, %d timed out, %.1f s",
                 len(pending), len(not_done), time.time() - t0)

    # Confirmation: a lookup hit only counts if a found fact states the claim.
    usage = {"split": usage}
    to_confirm = [(c["index"], c) for c in claims
                  if c["oracle"] and c["oracle"].get("found") and c["oracle"]["status"] != "unchecked"]
    if to_confirm and confirm and not SETTINGS.mock_llm:
        try:
            decision, cu = confirm_matches(to_confirm)
            usage["confirm"] = cu
        except Exception as exc:  # keep raw hits, but say so
            decision = None
            usage["confirm_error"] = str(exc)
        if decision is not None:
            for ci, c in to_confirm:
                o = c["oracle"]
                o["raw_status"] = o["status"]
                k = decision.get(ci)
                if k is not None and 0 <= k < len(o.get("found", [])):
                    o["confirmed_fact"] = o["found"][k]
                    if o.get("ids") and len(o["ids"]) == len(o["found"]):
                        o["ids"] = [o["ids"][k]]
                else:
                    o["status"] = "not_in_kg"
                    o["ids"] = []
                    o["reason"] = "related knowledge-graph facts were found, but none states the claim"

    for claim in claims:
        vlabel = claim["verifier_label"]
        if vlabel in ("supported", "entailed"):
            label = "derived" if any(e.startswith("D") for e in claim["evidence"]) else vlabel
        elif vlabel == "unsupported":
            label = claim["oracle"]["status"]
            if claim["oracle"].get("ids"):
                claim["evidence"] = claim["oracle"]["ids"]
        else:
            label = vlabel
        claim["label"] = label if label in LABELS else "unchecked"
        claim["evidence_triples"] = expand_to_triples(claim["evidence"], derived_by_id)
        cited = set(sentences[claim["sentence"]].get("evidence", []))
        claim["citation_ok"] = (set(claim["evidence_triples"]) <= cited) if claim["label"] in GROUNDED else None
    return claims, usage


def attach_segments(sentences: list[dict], claims: list[dict]) -> None:
    """Split each sentence into plain text and claim spans for highlighting."""
    for i, sent in enumerate(sentences):
        text = sent["text"]
        spans = []
        for c in (c for c in claims if c["sentence"] == i):
            c["rendered"] = False
            if not c["span"]:
                continue
            start = text.find(c["span"])
            if start < 0:
                start = text.lower().find(c["span"].lower())
            if start >= 0:
                spans.append((start, start + len(c["span"]), c))
        spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        segments, pos = [], 0
        for start, end, c in spans:
            if start < pos:
                continue  # overlapping span: listed under the sentence instead
            if start > pos:
                segments.append({"text": text[pos:start], "claim": None})
            segments.append({"text": text[start:end], "claim": c["index"]})
            c["rendered"] = True
            pos = end
        if pos < len(text):
            segments.append({"text": text[pos:], "claim": None})
        sent["segments"] = segments


def metrics(claims: list[dict], n_triples: int) -> dict:
    counts = Counter(c["label"] for c in claims)
    factual = [c for c in claims if c["label"] != "glue"]
    grounded = [c for c in factual if c["label"] in GROUNDED]
    covered = {t for c in grounded for t in c["evidence_triples"]}

    def ratio(a, b):
        return round(a / b, 3) if b else None

    return {
        "counts": {k: counts.get(k, 0) for k in LABELS},
        "claims": len(claims),
        "grounded_precision": ratio(len(grounded), len(factual)),
        "rule_backed": ratio(counts.get("derived", 0), len(grounded)),
        "leakage_rate": ratio(counts.get("leakage", 0), len(factual)),
        "triple_coverage": ratio(len(covered), n_triples),
        "glue_share": ratio(counts.get("glue", 0), len(claims)),
    }


def _mock(sentences, derived):
    """Deterministic fake verifier output, for UI work and tests."""
    out = []
    for i, s in enumerate(sentences):
        text = s["text"].rstrip(".")
        if s["evidence"]:
            out.append({"sentence": i, "span": text, "claim": text, "label": "supported",
                        "evidence": s["evidence"]})
        elif derived and "located" in text:
            out.append({"sentence": i, "span": text, "claim": text, "label": "supported",
                        "evidence": [derived[0]["did"]]})
        else:
            out.append({"sentence": i, "span": "later", "claim": "temporal ordering", "label": "glue",
                        "evidence": []})
            out.append({"sentence": i, "span": "famous prize", "claim": text, "label": "unsupported",
                        "evidence": [], "kg_subject": "Albert_Einstein",
                        "kg_object": "Nobel_Prize_in_Physics", "kg_literal": None})
    return out
