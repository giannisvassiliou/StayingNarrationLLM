"""Label-known benchmark for the audit (no human annotation).

For one selection S (the triples a writer would see) and its extracted
neighbourhood (a subset of the full KG), build a narrative-shaped text whose
sentences have known gold labels:

  dir          verbalises a triple in S
  rule         verbalises a rule-derived triple (D) that is not in S
  leakage      verbalises a true KG fact that is not in S and not derivable from it
  fabrication  an S triple with its object swapped for a same-predicate entity that is
               NOT linked to the subject in the KG (checked against the endpoint),
               or a date/number shifted to a value the subject does not have,
               or its relation swapped for one that does not hold between the two
               entities, which ARE linked ("relation swap": tests that a lookup hit
               on the right entities is not taken as support for the wrong relation)
  partial      an S fact plus an invented year qualifier
  glue         two S facts joined by an unstated cause ("Because A, B")

The audit is then run unchanged and scored per sentence. Gold labels come from
the KG, not from people. Sentences are template verbalisations; an optional
paraphrase pass (by a writer from a different model family than the verifier)
gives a harder variant, keeping only paraphrases that preserve every name and value.
"""
from __future__ import annotations

import random
import re

from .reasoner import LOCATED_IN
from .sparql import SparqlError, fast_lookups

GOLD_UNSUP = {"leakage", "fabrication", "partial"}
UNSUP_LABELS = {"leakage", "not_in_kg", "unchecked", "vague"}
GROUNDED_LABELS = {"supported", "derived", "entailed"}
_YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")


# ---------------------------------------------------------------- verbalisation

def verbalise(s_label: str, p_label: str, o_label: str, p: str = "", type_like: bool = False) -> str:
    if type_like or p_label in ("is a", "instance of"):
        art = "an" if o_label[:1].lower() in "aeiou" else "a"
        return f"{s_label} is {art} {o_label}."
    if p == LOCATED_IN or p_label == "located in":
        return f"{s_label} is located in {o_label}."
    return f"The {p_label} of {s_label} is {o_label}."


def _value(node: dict) -> str:
    v = str(node.get("value", node.get("label", "")))
    return re.sub(r"T00:00:00Z?$", "", v)  # Wikidata dates: 1855-01-01T00:00:00Z -> 1855-01-01


_NAME_LIKE = re.compile(r"\b(name|label|title|surname|nickname|pseudonym|alias)\b", re.I)
_TYPE_LIKE = {"is a", "instance of", "subclass of", "type"}


def _trivial(s_label: str, p_label: str, o_label: str) -> bool:
    """Facts readable off the name itself (official name, family name) or tautologies."""
    a, b = s_label.casefold().strip(), str(o_label).casefold().strip()
    return (not b or a == b or (len(b) >= 3 and b in a) or (len(a) >= 3 and a in b)
            or bool(_NAME_LIKE.search(p_label or "")))


# ---------------------------------------------------------------- construction

def build(sel: dict, cand: dict, source, rng_seed: int = 7, n_dir: int = 4, n_rule: int = 2,
          n_leak: int = 2, n_fab: int = 2, n_partial: int = 1, n_glue: int = 1, n_relswap: int = 2,
          check_endpoint: bool = True) -> dict:
    rng = random.Random(f"{sel['selection_id']}|{rng_seed}")
    nodes = cand["nodes"]
    S = sel["triples"]
    D = sel.get("derived", [])
    s_keys = {(t["s"], t["p"], t["o"]) for t in S}
    d_keys = {(d["s"], d["p"], d["o"]) for d in D}
    linked = {frozenset((t["s"], t["o"])) for t in S} | {frozenset((d["s"], d["o"])) for d in D}
    in_sel = {t["s"] for t in S} | {t["o"] for t in S if not t["o"].startswith("lit:")}
    label = lambda u: nodes.get(u, {}).get("label") or u.rsplit("/", 1)[-1].replace("_", " ")
    is_ent = lambda u: not u.startswith("lit:")
    items = []

    # dir
    for t in rng.sample(S, min(n_dir, len(S))):
        items.append({"gold": "dir", "text": verbalise(t["s_label"], t["p_label"], t["o_label"], t["p"]),
                      "basis": [t["tid"]], "labels": [t["s_label"], t["o_label"]]})

    # rule: prefer containment/subproperty, then type assertions
    rules = [d for d in D if d["rule"] in ("containment", "subproperty")]
    rules += [d for d in D if d["rule"] not in ("containment", "subproperty") and d.get("o_label")]
    for d in rules[:n_rule]:
        typ = d["rule"] in ("domain", "range", "subclass")
        items.append({"gold": "rule", "text": verbalise(d["s_label"], d["p_label"], d["o_label"], d["p"], typ),
                      "basis": [d["did"]], "labels": [d["s_label"], d["o_label"]]})

    # leakage: true KG facts about entities in the selection, not supplied, not derivable,
    # and not linking two entities that S/D already link (avoids relation-paraphrase ambiguity)
    H = [t for t in cand["triples"]
         if (t["s"], t["p"], t["o"]) not in s_keys | d_keys and t["s"] in in_sel
         and frozenset((t["s"], t["o"])) not in linked and label(t["s"]) and label(t["o"])]
    rng.shuffle(H)
    H = [t for t in H if not _trivial(label(t["s"]), t["p_label"],
                                      _value(nodes[t["o"]]) if nodes[t["o"]]["kind"] == "literal" else label(t["o"]))]
    for t in H[:n_leak]:
        o = nodes[t["o"]]
        ol = _value(o) if o["kind"] == "literal" else label(t["o"])
        items.append({"gold": "leakage", "text": verbalise(label(t["s"]), t["p_label"], ol, t["p"]),
                      "basis": [t["id"]], "labels": [label(t["s"]), ol]})

    # fabrication: object swap with a same-predicate entity not linked to the subject
    by_pred = {}
    for t in cand["triples"]:
        if is_ent(t["o"]):
            by_pred.setdefault(t["p"], set()).add(t["o"])
    cand_pairs = {frozenset((t["s"], t["o"])) for t in cand["triples"]}
    fabs = 0
    for t in rng.sample(S, len(S)):
        if fabs >= n_fab - 1 or not is_ent(t["o"]) or t["p_label"] in _TYPE_LIKE or t["p"].endswith(("#type", "P31", "P279")):
            continue  # types are hierarchical: a swapped class is often true by subsumption
        # not linked in the neighbourhood, and not linked by a rule-derived triple either
        # (a swap to a containing region, e.g., would be true by containment, not fabricated)
        alts = sorted(o for o in by_pred.get(t["p"], ()) if o not in (t["o"], t["s"])
                      and frozenset((t["s"], o)) not in cand_pairs and frozenset((t["s"], o)) not in linked)
        rng.shuffle(alts)
        for o2 in alts[:4]:
            if check_endpoint and not _absent_link(source, t["s"], o2):
                continue
            items.append({"gold": "fabrication", "kind": "object swap",
                          "text": verbalise(t["s_label"], t["p_label"], label(o2), t["p"]),
                          "basis": [t["tid"]], "labels": [t["s_label"], label(o2)]})
            fabs += 1
            break
    # relation swap: same two (linked) entities, a relation that does not hold between them.
    # Prefer a relation that some other subject has to the same object ("X death place Colon" in the
    # neighbourhood -> "Y birth place Colon" for a Y whose link to Colon is something else).
    p_label = {t["p"]: t["p_label"] for t in cand["triples"]}
    into = {}
    for t in cand["triples"]:
        if is_ent(t["o"]):
            into.setdefault(t["o"], set()).add(t["p"])
    ent_preds = sorted({t["p"] for t in cand["triples"] if is_ent(t["o"])})
    pair_preds = {}
    for t in cand["triples"]:
        pair_preds.setdefault(frozenset((t["s"], t["o"])), set()).add(t["p"])
    for d in D:
        pair_preds.setdefault(frozenset((d["s"], d["o"])), set()).add(d["p"])
    swaps = 0
    for t in rng.sample(S, len(S)):
        if swaps >= n_relswap:
            break
        if not is_ent(t["o"]) or t["p_label"] in _TYPE_LIKE or t["p"].endswith(("#type", "P31", "P279")):
            continue
        held = pair_preds.get(frozenset((t["s"], t["o"])), set())
        first = sorted(into.get(t["o"], set()) - held - {t["p"]})
        rest = [q for q in ent_preds if q not in held and q != t["p"] and q not in first]
        rng.shuffle(first)
        rng.shuffle(rest)
        for p2 in (first + rest)[:6]:
            lab2 = p_label.get(p2, "")
            if not lab2 or lab2 in _TYPE_LIKE or _NAME_LIKE.search(lab2) or lab2 == t["p_label"]:
                continue
            if check_endpoint and not _relation_absent(source, t["s"], t["o"], p2):
                continue
            items.append({"gold": "fabrication", "kind": "relation swap",
                          "text": verbalise(t["s_label"], lab2, t["o_label"], p2),
                          "basis": [t["tid"]], "labels": [t["s_label"], t["o_label"]],
                          "true_relation": t["p_label"], "swap_relation": lab2})
            swaps += 1
            break

    # value shift on a dated/numeric literal of an entity in the selection
    lits = [t for t in cand["triples"] if t["s"] in in_sel and not is_ent(t["o"])
            and _YEAR.search(_value(nodes[t["o"]]))]
    rng.shuffle(lits)
    for t in lits:
        if fabs >= n_fab:
            break
        val = _value(nodes[t["o"]])
        year = _YEAR.search(val).group(1)
        own = " ".join(_value(nodes[x["o"]]) for x in cand["triples"] if x["s"] == t["s"] and not is_ent(x["o"]))
        for k in (7, -7, 13, -13):
            ny = str(int(year) + k)
            if ny in own or (check_endpoint and not _absent_value(source, t["s"], ny)):
                continue
            items.append({"gold": "fabrication", "kind": "value shift",
                          "text": verbalise(label(t["s"]), t["p_label"], val.replace(year, ny, 1), t["p"]),
                          "basis": [t["id"]], "labels": [label(t["s"]), ny]})
            fabs += 1
            break

    # partial: a supplied fact plus an invented year
    ents = [t for t in S if is_ent(t["o"])]
    for t in rng.sample(ents, min(n_partial, len(ents))):
        own = " ".join(_value(nodes[x["o"]]) for x in cand["triples"]
                       if x["s"] in (t["s"], t["o"]) and not is_ent(x["o"]))
        for _ in range(20):
            y = str(rng.randint(1720, 1990))
            if y not in own and (not check_endpoint or _absent_value(source, t["s"], y)):
                base = verbalise(t["s_label"], t["p_label"], t["o_label"], t["p"])
                items.append({"gold": "partial", "text": f"Since {y}, {base[0].lower()}{base[1:]}",
                              "basis": [t["tid"]], "labels": [t["s_label"], t["o_label"], y]})
                break

    # glue: an unstated cause between two supplied facts
    if len(S) >= 2:
        for _ in range(n_glue):
            a, b = rng.sample(S, 2)
            va = verbalise(a["s_label"], a["p_label"], a["o_label"], a["p"]).rstrip(".")
            vb = verbalise(b["s_label"], b["p_label"], b["o_label"], b["p"])
            items.append({"gold": "glue", "text": f"Because {va[0].lower()}{va[1:]}, {vb[0].lower()}{vb[1:]}",
                          "basis": [a["tid"], b["tid"]], "labels": [a["o_label"], b["o_label"]]})

    rng.shuffle(items)
    for i, it in enumerate(items):
        it["index"] = i
    return {"selection_id": sel["selection_id"], "seed": sel["seed"], "source": sel["source"],
            "variant": "template", "items": items,
            "counts": {g: sum(it["gold"] == g for it in items)
                       for g in ("dir", "rule", "leakage", "fabrication", "partial", "glue")}}


def _absent_link(source, s, o) -> bool:
    if getattr(source, "fixture", False):
        return True
    try:
        with fast_lookups(20, retries=2):
            return not source.oracle_direct(s, o) and not source.oracle_path(s, o)
    except SparqlError:
        return False  # unknown: do not use as gold


def _relation_absent(source, s, o, p) -> bool:
    """True if neither (s p o) nor (o p s) is in the KG; s and o are linked by some other relation."""
    if getattr(source, "fixture", False):
        return True
    try:
        with fast_lookups(20, retries=2):
            return all(row[1] != p for row in source.oracle_direct(s, o))
    except SparqlError:
        return False


def _absent_value(source, s, value) -> bool:
    if getattr(source, "fixture", False):
        return True
    try:
        with fast_lookups(20, retries=2):
            return not source.oracle_literal(s, value)
    except SparqlError:
        return False


# ---------------------------------------------------------------- paraphrase variant

PARA_SYSTEM = ("Rewrite each sentence so that it reads naturally. Keep every name, number and date exactly "
               "as written. Do not add, remove or change any fact, and do not merge or split sentences.")
PARA_SPEC = ('Return only a JSON object of this form: {"sentences": ["<rewritten sentence 1>", ...]}, '
             "with exactly one rewritten sentence per input sentence, in the same order.")


def paraphrase(bench: dict, writer: str) -> dict:
    """Paraphrased copy; a sentence keeps its template form unless every name/value survives."""
    from .llm import call_json, call_tool, is_claude

    numbered = "\n".join(f"{i + 1}. {it['text']}" for i, it in enumerate(bench["items"]))
    if is_claude(writer):
        tool = {"name": "rewrite", "description": "Rewritten sentences.",
                "input_schema": {"type": "object", "properties": {
                    "sentences": {"type": "array", "items": {"type": "string"}}}, "required": ["sentences"]}}
        out, _ = call_tool(writer, PARA_SYSTEM, numbered, tool, max_tokens=4096)
    else:
        out, _ = call_json(writer, PARA_SYSTEM, numbered, PARA_SPEC, max_tokens=2048)
    new = [dict(it) for it in bench["items"]]
    got = out.get("sentences") if isinstance(out.get("sentences"), list) else []
    kept = 0
    for it, para in zip(new, got + [None] * (len(new) - len(got))):
        para = str(para).strip() if para else ""
        if para and all(lab.casefold() in para.casefold() for lab in it["labels"] if lab):
            it["template"] = it["text"]
            it["text"] = para
            it["paraphrased"] = True
            kept += 1
        else:
            it["paraphrased"] = False
    return dict(bench, variant=f"paraphrase:{writer}", items=new, paraphrased=kept)


# ---------------------------------------------------------------- scoring

def as_narrative(bench: dict) -> dict:
    return {"title": bench["seed"]["label"],
            "sentences": [{"text": it["text"], "evidence": []} for it in bench["items"]]}


def score(bench: dict, claims: list[dict]) -> list[dict]:
    """Per-sentence outcome: what the audit said about each gold sentence."""
    rows = []
    for it in bench["items"]:
        cl = [c for c in claims if c["sentence"] == it["index"]]
        labels = [c["label"] for c in cl]
        factual = [l for l in labels if l != "glue"]
        unsup = [l for l in factual if l in UNSUP_LABELS]
        if not cl:
            pred = "missing"
        elif unsup:
            pred = next(l for l in ("leakage", "not_in_kg", "vague", "unchecked") if l in unsup)
        elif "derived" in factual:
            pred = "rule"
        elif factual:
            pred = "grounded"
        else:
            pred = "glue_only"
        rows.append({"index": it["index"], "gold": it["gold"], "kind": it.get("kind"),
                     "paraphrased": it.get("paraphrased"), "pred": pred,
                     "pred_unsup": bool(unsup), "glue_flagged": "glue" in labels, "labels": labels})
    return rows
