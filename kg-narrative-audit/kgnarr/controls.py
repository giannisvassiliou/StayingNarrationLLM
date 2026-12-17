"""Renamed-entity control.

Every entity in the selected subgraph gets a consistent fictional name, so the
writer cannot draw on anything it knows about the real entities. Literals keep
their values (with real names inside them replaced). Leakage is impossible by
construction; what remains measurable is (a) how much the writer still adds
that the triples do not state, and (b) whether it recognises the real entity
anyway and names it ("identity leak").
"""
from __future__ import annotations

import copy
import hashlib
import re

_ON = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "dr", "kr", "st", "tr", "gl"]
_V = ["a", "e", "i", "o", "u", "ai", "ei", "ou"]
_CO = ["", "n", "r", "s", "l", "m", "th", "x"]


_TYPE_P = ("#type", "/P31", "/P279", "#subClassOf")
_COMMON = {"the", "and", "film", "city", "people", "person", "university", "school", "state", "county",
           "district", "province", "region", "music", "group", "award", "prize", "national", "american",
           "british", "english", "united", "kingdom", "states", "republic", "church", "saint", "north",
           "south", "east", "west", "new"}


def _name_variants(label: str) -> list[str]:
    """The full label, the label without a parenthetical disambiguator, and distinctive words
    (capitalised, >= 5 letters, not a common word) - the forms a writer or a literal may use."""
    out = [label]
    bare = re.sub(r"\s*\([^)]*\)", "", label).strip()
    if bare and bare != label:
        out.append(bare)
    for w in re.findall(r"[A-Z][\w'-]{4,}", bare or label):
        if w.casefold() not in _COMMON and w not in out:
            out.append(w)
    return out


def _class_nodes(sel: dict) -> set[str]:
    """Objects of type/subclass triples: generic classes ("film", "human") are not identities."""
    return {t["o"] for t in sel["triples"] + sel.get("derived", [])
            if t["p"].endswith(_TYPE_P) or t.get("p_label") in ("is a", "instance of", "subclass of")}


def pseudo_name(key: str, words: int, salt: str) -> str:
    h = int(hashlib.sha1((salt + "|" + key).encode("utf-8")).hexdigest(), 16)
    parts = []
    for _ in range(max(1, min(3, words))):
        syl = 2 + h % 2
        h //= 2
        w = ""
        for _ in range(syl):
            w += _ON[h % len(_ON)]
            h //= len(_ON)
            w += _V[h % len(_V)]
            h //= len(_V)
        w += _CO[h % len(_CO)]
        h //= len(_CO)
        parts.append(w.capitalize())
    return " ".join(parts)


def rename_selection(sel: dict, salt: str = "renamed-v1") -> dict:
    """A copy of a selection with fictional entity names (same structure, same IDs)."""
    new = copy.deepcopy(sel)
    classes = _class_nodes(sel) - {sel["seed"]["uri"]}
    originals = {n["id"]: n["label"] for n in sel["nodes"]
                 if n.get("kind") in ("seed", "entity") and n["id"] not in classes}
    taken = {lab.casefold() for lab in originals.values()}
    mapping = {}
    for uri in sorted(originals):
        lab = originals[uri]
        k = 0
        while True:
            name = pseudo_name(f"{uri}#{k}", len(lab.split()), salt)
            if name.casefold() not in taken:
                break
            k += 1
        taken.add(name.casefold())
        mapping[uri] = name

    # replace real names inside literals, longest form first ("Tim Sullivan (director)", "Tim Sullivan", "Sullivan")
    forms = [(v, mapping[u]) for u, lab in originals.items() for v in _name_variants(lab) if len(v) >= 4]
    pats = [(re.compile(r"\b" + re.escape(v) + r"\b"), rep) for v, rep in sorted(forms, key=lambda x: -len(x[0]))]

    def scrub(text):
        for pat, rep in pats:
            text = pat.sub(rep, text)
        return text

    for n in new["nodes"]:
        if n["id"] in mapping:
            n["label"] = mapping[n["id"]]
        elif n.get("kind") == "literal":
            n["label"] = scrub(n["label"])
            if "value" in n:
                n["value"] = scrub(n["value"])
    for t in new["triples"]:
        t["s_label"] = mapping.get(t["s"], t["s_label"])
        t["o_label"] = mapping[t["o"]] if t["o"] in mapping else scrub(t["o_label"])
    for d in new.get("derived", []):
        d["s_label"] = mapping.get(d["s"], d["s_label"])
        d["o_label"] = mapping.get(d["o"], d["o_label"])
    new["seed"]["label"] = mapping.get(sel["seed"]["uri"], sel["seed"]["label"])
    new["selection_id"] = sel["selection_id"] + "rn"
    new["renamed"] = {u: {"original": originals[u], "fictional": mapping[u]} for u in mapping}
    return new


def identity_leaks(run: dict, renamed: dict, renamed_sel: dict | None = None) -> list[dict]:
    """Real names that appear in a narrative written from a renamed selection.

    A name form that also occurs in the renamed input itself is not counted as recognition
    (the writer could have copied it); it is reported with kind="in_input" so the scrubbing can be fixed.
    """
    input_text = ""
    if renamed_sel is not None:
        input_text = " ".join([renamed_sel["seed"]["label"]] +
                              [f'{t["s_label"]} {t["o_label"]}' for t in renamed_sel["triples"]])
    hits, seen = [], set()
    for u, m in renamed.items():
        lab = m["original"]
        for s in run["sentences"]:
            for c in _name_variants(lab):
                if len(c) < 4 or not re.search(r"\b" + re.escape(c) + r"\b", s["text"]):
                    continue
                if (c, s["index"]) in seen:
                    break
                seen.add((c, s["index"]))
                kind = "in_input" if input_text and re.search(r"\b" + re.escape(c) + r"\b", input_text) else "recognised"
                hits.append({"uri": u, "original": lab, "matched": c, "sentence": s["index"],
                             "kind": kind, "text": s["text"]})
                break
    return hits
