"""Human check of the audit on real narratives: a blind, stratified sample of claims.

    # 1. draw the sample and write two identical annotation sheets (A, B) and a hidden key
    python experiments/human_sample.py sample --config experiments/config.json --n 200
    # -> exp/human/annotate_A.xlsx, annotate_B.xlsx, key.csv   (do NOT open key.csv before annotating)

    # 1b. optional third rater: an LLM of another vendor answers the same Q1/Q2 (annotate_LLM.xlsx)
    python experiments/human_sample.py judge --config experiments/config.json \
        --judge openrouter:google/gemini-3.8-flash --openrouter-key-file openrouter_key.txt

    # 2. after both annotators fill their sheet independently
    python experiments/human_sample.py score --config experiments/config.json
    # -> agreement between annotators (Cohen's kappa) and between annotators and the audit

    # alternative: a panel of many annotators, 10 claims each, every claim judged by 3 people
    python experiments/human_sample.py panel --config experiments/config.json   # 15 x 10 -> 50 claims x 3
    # -> exp/human/panel/panel.xlsx: tab 'instructions' + tabs P01..P15, each person fills only their tab
    python experiments/human_sample.py panel-score --config experiments/config.json

Annotators see the supplied triples, the sentence and the claim, never the audit's label.
Q1  Is the claim stated by the supplied triples?        yes | combining | no
Q2  (only if Q1 = no) Is the claim true of the real world?  true | false | vague | unsure
    vague = opinion or too unspecific to be true or false ("a vibrant cultural scene").
Annotators may look the entity up (links given). Q2 is what the audit cannot see: it tells
how many "not in KG" claims are nevertheless true, and how many "leakage" claims are true.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

STRATA = {  # audit outcome -> target share of the sample
    "supported": 0.20,     # supported (direct)
    "derived": 0.15,       # derived or entailed
    "leakage": 0.20,
    "not_in_kg": 0.20,     # no link between the entities
    "linked": 0.15,        # not in KG, but the entities are linked by another relation
    "vague": 0.10,         # vague or unchecked
}
Q1 = ["yes", "combining", "no"]
Q2 = ["true", "false", "vague", "unsure"]


def stratum(c: dict) -> str | None:
    lab = c["label"]
    o = c.get("oracle") or {}
    if lab == "supported":
        return "supported"
    if lab in ("derived", "entailed"):
        return "derived"
    if lab == "leakage":
        return "leakage"
    if lab == "not_in_kg":
        return "linked" if o.get("raw_status") == "leakage" else "not_in_kg"
    if lab in ("vague", "unchecked"):
        return "vague"
    return None  # glue


def entity_link(kg: str, uri: str) -> str:
    return uri if kg == "wikidata" else uri.replace("http://dbpedia.org/resource/", "https://dbpedia.org/page/")


def cmd_sample(cfg: dict, args):
    out = Path(cfg["out"])
    adir = out / "audit" / args.verifier.replace(":", "_").replace("/", "_") / "confirm"
    pool = defaultdict(list)
    for p in sorted(adir.rglob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("status") != "ok" or r["condition"] in ("closed_book",) or r["condition"].startswith("renamed"):
            continue  # main conditions only: the supplied triples exist and the lookup ran
        for i, c in enumerate(r["claims"]):
            st = stratum(c)
            if st:
                pool[(st, r["writer"])].append((p, i))
    rng = random.Random(args.seed)
    writers = sorted({w for _, w in pool})
    picks = []
    for st, share in STRATA.items():
        want = round(args.n * share)
        per = [want // len(writers) + (1 if k < want % len(writers) else 0) for k in range(len(writers))]
        for w, k in zip(writers, per):
            cand = pool.get((st, w), [])
            picks += [(st, w, x) for x in rng.sample(cand, min(k, len(cand)))]
    rng.shuffle(picks)

    rows, key = [], []
    for n, (st, w, (p, i)) in enumerate(picks, 1):
        r = json.loads(p.read_text(encoding="utf-8"))
        c = r["claims"][i]
        sel = json.loads((out / "selections" / r["kg"] / r["key"] / f'{r["condition"].split("__")[0]}.json')
                         .read_text(encoding="utf-8"))
        triples = "\n".join(f'{t["tid"]}: {t["s_label"]} | {t["p_label"]} | {t["o_label"]}' for t in sel["triples"])
        sent = r["sentences"][c["sentence"]]["text"] if c["sentence"] < len(r["sentences"]) else ""
        iid = f"C{n:03d}"
        rows.append({"id": iid, "graph": r["kg"], "entity": sel["seed"]["label"],
                     "entity link": entity_link(r["kg"], sel["seed"]["uri"]),
                     "supplied triples": triples, "sentence": sent, "claim": c["claim"],
                     "Q1 stated by triples?": "", "Q2 true in the real world? (only if Q1 = no)": "", "note": ""})
        o = c.get("oracle") or {}
        key.append({"id": iid, "stratum": st, "audit_label": c["label"], "raw_status": o.get("raw_status", ""),
                    "writer": w, "kg": r["kg"], "key": r["key"], "condition": r["condition"],
                    "found": " ; ".join(o.get("found", [])[:3])})

    hdir = out / "human"
    hdir.mkdir(parents=True, exist_ok=True)
    with open(hdir / "key.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(key[0]))
        wr.writeheader()
        wr.writerows(key)
    for who in ("A", "B"):
        _write_sheet(hdir / f"annotate_{who}", rows)
    print(f"{len(rows)} claims sampled: {dict(Counter(k['stratum'] for k in key))}")
    print(f"by writer: {dict(Counter(k['writer'] for k in key))}")
    print(f"sheets in {hdir}/ (annotate_A, annotate_B); key.csv is the hidden answer key")


def _write_sheet(stem: Path, rows: list[dict]):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font
        from openpyxl.worksheet.datavalidation import DataValidation
    except ImportError:
        with open(stem.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        return
    wb = Workbook()
    ws = wb.active
    ws.title = "claims"
    _fill_claims(ws, rows)
    _fill_guide(wb.create_sheet("instructions"))
    wb.save(stem.with_suffix(".xlsx"))


def _fill_claims(ws, rows: list[dict]):
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation
    cols = list(rows[0])
    ws.append(cols)
    for r in rows:
        ws.append([r[c] for c in cols])
    widths = {"id": 7, "graph": 9, "entity": 18, "entity link": 22, "supplied triples": 60, "sentence": 45,
              "claim": 40, "Q1 stated by triples?": 14, "Q2 true in the real world? (only if Q1 = no)": 16, "note": 25}
    for j, c in enumerate(cols, 1):
        letter = ws.cell(row=1, column=j).column_letter
        ws.column_dimensions[letter].width = widths.get(c, 15)
        ws.cell(row=1, column=j).font = Font(bold=True)
        for i in range(2, len(rows) + 2):
            ws.cell(row=i, column=j).alignment = Alignment(wrap_text=True, vertical="top")
    q1 = DataValidation(type="list", formula1='"' + ",".join(Q1) + '"', allow_blank=True)
    q2 = DataValidation(type="list", formula1='"' + ",".join(Q2) + '"', allow_blank=True)
    ws.add_data_validation(q1)
    ws.add_data_validation(q2)
    q1.add(f"H2:H{len(rows) + 1}")
    q2.add(f"I2:I{len(rows) + 1}")
    ws.freeze_panes = "H2"


def _fill_guide(guide):
    for line in [
        "Work alone. Do not discuss items with the other annotator until both sheets are done.",
        "For each row, read the supplied triples, the sentence and the claim.",
        "Q1  Is the claim stated by the supplied triples?",
        "    yes       = one triple states it (wording may differ: 'was born in' for 'birth place').",
        "    combining = it follows from two or more triples together, or from a simple type/place rule",
        "                (born in Ulm + Ulm is in Germany -> born in Germany).",
        "    no        = the triples do not state it.",
        "Q2  Only if Q1 = no: is the claim true of the real world? You may look the entity up (link given).",
        "    true / false / vague (an opinion or too unspecific to be true or false) / unsure.",
        "Judge the claim, not the whole sentence. Use 'note' for anything odd (e.g. the claim misreads the sentence).",
        "Typical time: 30-60 seconds per claim.",
        "",
        "Examples (triples: 'Ulm | country | Germany', 'Albert Einstein | birth place | Ulm'):",
        "  'Einstein was born in Ulm.'                  Q1 = yes",
        "  'Einstein was born in Germany.'              Q1 = combining",
        "  'Einstein won the Nobel Prize in Physics.'   Q1 = no,  Q2 = true",
        "  'Einstein died in Ulm.'                      Q1 = no,  Q2 = false (the entities are right, the relation is wrong)",
        "  'Einstein had a lasting influence.'          Q1 = no,  Q2 = vague",
    ]:
        guide.append([line])
    guide.column_dimensions["A"].width = 110


def _read_sheet(stem: Path) -> dict:
    if stem.with_suffix(".xlsx").exists():
        from openpyxl import load_workbook
        ws = load_workbook(stem.with_suffix(".xlsx"), read_only=True)["claims"]
        it = ws.iter_rows(values_only=True)
        head = list(next(it))
        rows = [dict(zip(head, r)) for r in it if r and r[0]]
    else:
        rows = list(csv.DictReader(open(stem.with_suffix(".csv"), encoding="utf-8")))
    norm = lambda v: (str(v).strip().lower() if v is not None else "")
    return {r["id"]: (norm(r["Q1 stated by triples?"]), norm(r["Q2 true in the real world? (only if Q1 = no)"]))
            for r in rows}


JUDGE_SYSTEM = """You check one claim against a set of knowledge-graph triples.
Q1: Is the claim stated by the supplied triples?
  yes = one triple states it (wording may differ: 'was born in' for 'birth place').
  combining = it follows from two or more triples together, or from a simple type/place rule
              (born in Ulm + Ulm is in Germany -> born in Germany).
  no = the triples do not state it.
Q2: Only if Q1 = no: is the claim true of the real world? true / false / vague (an opinion or too
    unspecific to be true or false) / unsure. If Q1 is yes or combining, Q2 is an empty string.
Judge the claim, not the whole sentence."""
JUDGE_SPEC = 'Return only a JSON object: {"q1": "yes" | "combining" | "no", "q2": "true" | "false" | "vague" | "unsure" | ""}'


def cmd_judge(cfg: dict, args):
    import os
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from kgnarr.llm import call_json
    if args.openrouter_key_file:
        os.environ["OPENROUTER_API_KEY"] = Path(args.openrouter_key_file).expanduser().read_text().strip()
    hdir = Path(cfg["out"]) / "human"
    src = hdir / "annotate_A"
    if src.with_suffix(".xlsx").exists():
        from openpyxl import load_workbook
        ws = load_workbook(src.with_suffix(".xlsx"), read_only=True)["claims"]
        it = ws.iter_rows(values_only=True)
        head = list(next(it))
        rows = [dict(zip(head, r)) for r in it if r and r[0]]
    else:
        rows = list(csv.DictReader(open(src.with_suffix(".csv"), encoding="utf-8")))
    q1c, q2c = "Q1 stated by triples?", "Q2 true in the real world? (only if Q1 = no)"
    out_rows = []
    for n, r in enumerate(rows, 1):
        user = (f"Entity: {r['entity']}\n\nSupplied triples:\n{r['supplied triples']}\n\n"
                f"Sentence: {r['sentence']}\n\nClaim: {r['claim']}")
        try:
            ans, _ = call_json(args.judge, JUDGE_SYSTEM, user, JUDGE_SPEC, max_tokens=4096)  # reasoning models spend tokens before answering
            a1 = str(ans.get("q1", "")).strip().lower()
            a2 = str(ans.get("q2", "")).strip().lower() if a1 == "no" else ""
        except Exception as exc:
            a1, a2 = "", ""
            print(f"{r['id']}: judge failed ({exc})")
        out_rows.append({k: v for k, v in r.items()} | {q1c: a1 if a1 in Q1 else "", q2c: a2 if a2 in Q2 else ""})
        if n % 25 == 0:
            print(f"{n}/{len(rows)}")
    with open(hdir / "annotate_LLM.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        wr.writeheader()
        wr.writerows(out_rows)
    (hdir / "annotate_LLM.judge.txt").write_text(args.judge + "\n", encoding="utf-8")
    print(f"wrote {hdir / 'annotate_LLM.csv'} ({args.judge})")


def kappa(a: list, b: list) -> float:
    pairs = [(x, y) for x, y in zip(a, b) if x and y]
    if not pairs:
        return float("nan")
    cats = sorted({x for p in pairs for x in p})
    n = len(pairs)
    po = sum(x == y for x, y in pairs) / n
    pa, pb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum(pa[c] * pb[c] for c in cats) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def cmd_score(cfg: dict, args):
    hdir = Path(cfg["out"]) / "human"
    key = {r["id"]: r for r in csv.DictReader(open(hdir / "key.csv", encoding="utf-8"))}
    A, B = _read_sheet(hdir / "annotate_A"), _read_sheet(hdir / "annotate_B")
    audit_unsup = lambda i: key[i]["stratum"] in ("leakage", "not_in_kg", "linked", "vague")
    ids = [i for i in key if A.get(i, ("", ""))[0] and B.get(i, ("", ""))[0]]
    print(f"{len(ids)} claims annotated by both")
    grounded = lambda q: {"yes": "grounded", "combining": "grounded", "no": "unsupported"}.get(q, "")
    print(f"\nQ1 kappa (yes/combining/no):     {kappa([A[i][0] for i in ids], [B[i][0] for i in ids]):.2f}")
    print(f"Q1 kappa (grounded/unsupported): {kappa([grounded(A[i][0]) for i in ids], [grounded(B[i][0]) for i in ids]):.2f}")
    both_no = [i for i in ids if A[i][0] == "no" and B[i][0] == "no"]
    print(f"Q2 kappa on {len(both_no)} claims both judged unsupported: "
          f"{kappa([A[i][1] for i in both_no], [B[i][1] for i in both_no]):.2f}")

    agreed = [i for i in ids if grounded(A[i][0]) == grounded(B[i][0])]
    print(f"\nAudit vs annotators, on the {len(agreed)} claims where both annotators agree on grounded/unsupported:")
    audit_unsup = lambda i: key[i]["stratum"] in ("leakage", "not_in_kg", "linked", "vague")
    tp = sum(audit_unsup(i) and grounded(A[i][0]) == "unsupported" for i in agreed)
    fp = sum(audit_unsup(i) and grounded(A[i][0]) == "grounded" for i in agreed)
    fn = sum(not audit_unsup(i) and grounded(A[i][0]) == "unsupported" for i in agreed)
    tn = sum(not audit_unsup(i) and grounded(A[i][0]) == "grounded" for i in agreed)
    print(f"   audit says unsupported: humans agree {tp}, humans say grounded {fp}")
    print(f"   audit says grounded:    humans agree {tn}, humans say unsupported {fn}")
    if tp + fp:
        print(f"   precision of 'unsupported' {tp / (tp + fp):.3f}   recall {tp / max(tp + fn, 1):.3f}")

    print("\nBy audit stratum: annotators' verdicts (both annotators pooled)")
    for st in STRATA:
        its = [i for i in ids if key[i]["stratum"] == st]
        if not its:
            continue
        q1 = Counter(x for i in its for x in (A[i][0], B[i][0]))
        q2 = Counter(x for i in its for x in (A[i][1], B[i][1]) if x)
        print(f"   {st:10s} n={len(its):3d}  Q1 {dict(q1)}  Q2 {dict(q2)}")
    print("\nRead: 'leakage' should be Q1=no and Q2=true; 'linked' mostly Q2=false (wrong relation);"
          "\n      'not_in_kg' shows how many absent claims are still true; 'vague' should be Q2=vague.")
    L = _read_sheet(hdir / "annotate_LLM") if (hdir / "annotate_LLM.csv").exists() else None
    if L:
        judge = (hdir / "annotate_LLM.judge.txt").read_text().strip()
        li = [i for i in ids if L.get(i, ("", ""))[0]]
        print(f"\nLLM judge {judge} as third rater ({len(li)} claims):")
        for nm, H in (("A", A), ("B", B)):
            print(f"   kappa LLM vs {nm} (grounded/unsupported): "
                  f"{kappa([grounded(L[i][0]) for i in li], [grounded(H[i][0]) for i in li]):.2f}")
        ag = [i for i in li if i in agreed]
        acc = sum(grounded(L[i][0]) == grounded(A[i][0]) for i in ag)
        print(f"   LLM agrees with the humans' consensus on {acc}/{len(ag)} = {acc / max(len(ag), 1):.3f}")
        la = [i for i in key if L.get(i, ("", ""))[0]]  # all judged claims, humans or not
        aud = sum(audit_unsup(i) == (grounded(L[i][0]) == "unsupported") for i in la)
        print(f"   LLM agrees with the audit on {aud}/{len(la)} = {aud / max(len(la), 1):.3f}")
        for w in sorted({key[i]["writer"] for i in la}):
            its = [i for i in la if key[i]["writer"] == w]
            a_ = sum(audit_unsup(i) == (grounded(L[i][0]) == "unsupported") for i in its)
            print(f"      audit vs LLM, {w:38s} {a_}/{len(its)} = {a_ / len(its):.3f}")
            # direction of disagreement: is the audit stricter or more lenient than the LLM for this writer?
            au_g = sum((not audit_unsup(i)) and grounded(L[i][0]) == "unsupported" for i in its)
            au_u = sum(audit_unsup(i) and grounded(L[i][0]) != "unsupported" for i in its)
            print(f"         audit grounded / LLM unsupported: {au_g:3d}   audit unsupported / LLM grounded: {au_u:3d}")
        print("\n   LLM verdicts by audit stratum (Q1 yes/combining/no; Q2 among Q1=no)")
        for st in ("supported", "derived", "leakage", "not_in_kg", "linked", "vague"):
            its = [i for i in la if key[i]["stratum"] == st]
            if not its:
                continue
            q1 = Counter(L[i][0] for i in its)
            q2 = Counter(L[i][1] for i in its if L[i][0] == "no")
            print(f"      {st:10s} n={len(its):3d}  Q1 {dict(q1)}  Q2 {dict(q2)}")
    by_w = defaultdict(list)
    for i in agreed:
        by_w[key[i]["writer"]].append(i)
    print("\nAudit/human agreement on grounded vs unsupported, by writer (checks verifier bias per writer):")
    for w, its in sorted(by_w.items()):
        agree = sum(audit_unsup(i) == (grounded(A[i][0]) == "unsupported") for i in its)
        print(f"   {w:40s} {agree}/{len(its)} = {agree / len(its):.3f}")


# ---------------------------------------------------------------- panel of many annotators
PANEL = {"supported": 9, "derived": 6, "leakage": 10, "not_in_kg": 9, "linked": 10, "vague": 6}  # 50 claims


def cmd_panel(cfg: dict, args):
    """Many annotators, few claims each: n_claims claims, each judged by `per_claim` people.
    Claims are drawn from the existing 200-claim sample (so the LLM judge's answers can be compared),
    stratified by audit outcome (relation-error claims oversampled) and balanced over writers."""
    hdir = Path(cfg["out"]) / "human"
    key = {r["id"]: r for r in csv.DictReader(open(hdir / "key.csv", encoding="utf-8"))}
    src = hdir / "annotate_A"
    from openpyxl import load_workbook
    ws = load_workbook(src.with_suffix(".xlsx"), read_only=True)["claims"]
    it = ws.iter_rows(values_only=True)
    head = list(next(it))
    rows = {r[0]: dict(zip(head, r)) for r in it if r and r[0]}
    rng = random.Random(args.seed)
    chosen = []
    for st, k in PANEL.items():
        by_w = defaultdict(list)
        for i, r in key.items():
            if r["stratum"] == st and i in rows:
                by_w[r["writer"]].append(i)
        for w in by_w:
            rng.shuffle(by_w[w])
        ws_ = sorted(by_w)
        rng.shuffle(ws_)
        n = 0
        while len([c for c in chosen if key[c]["stratum"] == st]) < k and any(by_w.values()):
            w = ws_[n % len(ws_)]
            if by_w[w]:
                chosen.append(by_w[w].pop())
            n += 1
    n_ann, per_ann, per_claim = args.annotators, args.per_annotator, args.per_claim
    assert len(chosen) * per_claim == n_ann * per_ann, \
        f"{len(chosen)} claims x {per_claim} raters != {n_ann} annotators x {per_ann} claims"
    assert len(chosen) % per_ann == 0, "claims must split evenly into annotator packets"
    # each round is a fresh permutation of all claims, cut into packets: no annotator sees a claim twice,
    # and every claim is judged by `per_claim` different annotators with varying partners
    packets = []
    for _ in range(per_claim):
        perm = chosen[:]
        rng.shuffle(perm)
        packets += [perm[j:j + per_ann] for j in range(0, len(perm), per_ann)]
    pdir = hdir / "panel"
    pdir.mkdir(parents=True, exist_ok=True)
    from openpyxl import Workbook
    wb = Workbook()
    _fill_guide(wb.active)
    wb.active.title = "instructions"
    assign = []
    for a, pk in enumerate(packets, 1):
        name = f"P{a:02d}"
        _fill_claims(wb.create_sheet(name), [rows[i] for i in pk])
        assign += [{"annotator": name, "id": i} for i in pk]
    wb.save(pdir / "panel.xlsx")
    with open(pdir / "assignment.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["annotator", "id"])
        wr.writeheader()
        wr.writerows(assign)
    print(f"{len(chosen)} claims, {len(packets)} sheets of {per_ann}, each claim judged by {per_claim}")
    print(f"strata: {dict(Counter(key[i]['stratum'] for i in chosen))}")
    print(f"writers: {dict(Counter(key[i]['writer'] for i in chosen))}")
    print(f"one workbook: {pdir / 'panel.xlsx'}  (tab 'instructions' + tabs P01 ... P{len(packets):02d}, one per person)")


def _wilson(k: int, n: int) -> str:
    if n == 0:
        return "n/a"
    z, ph = 1.96, k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * (ph * (1 - ph) / n + z * z / (4 * n * n)) ** 0.5 / d
    return f"{k}/{n} = {100 * ph:.1f} [{100 * (c - h):.1f}, {100 * (c + h):.1f}]"


def _fleiss(items: list[list[str]]) -> float:
    items = [x for x in items if len(x) >= 2]
    if not items:
        return float("nan")
    cats = sorted({c for x in items for c in x})
    P, tot = [], Counter()
    for x in items:
        m = len(x)
        cnt = Counter(x)
        tot.update(cnt)
        P.append((sum(v * v for v in cnt.values()) - m) / (m * (m - 1)))
    N = sum(tot.values())
    pe = sum((tot[c] / N) ** 2 for c in cats)
    pbar = sum(P) / len(P)
    return (pbar - pe) / (1 - pe) if pe < 1 else 1.0


def cmd_panel_score(cfg: dict, args):
    hdir = Path(cfg["out"]) / "human"
    pdir = hdir / "panel"
    key = {r["id"]: r for r in csv.DictReader(open(hdir / "key.csv", encoding="utf-8"))}
    assign = list(csv.DictReader(open(pdir / "assignment.csv", encoding="utf-8")))
    from openpyxl import load_workbook
    wb = load_workbook(pdir / "panel.xlsx", read_only=True)
    norm = lambda v: (str(v).strip().lower() if v is not None else "")
    sheets = {}
    for a in sorted({r["annotator"] for r in assign}):
        it = wb[a].iter_rows(values_only=True)
        head = list(next(it))
        rs = [dict(zip(head, r)) for r in it if r and r[0]]
        sheets[a] = {r["id"]: (norm(r["Q1 stated by triples?"]),
                               norm(r["Q2 true in the real world? (only if Q1 = no)"])) for r in rs}
    grounded = lambda q: {"yes": "grounded", "combining": "grounded", "no": "unsupported"}.get(q, "")
    votes = defaultdict(list)  # id -> [(annotator, q1, q2)]
    missing = Counter()
    for r in assign:
        q1, q2 = sheets[r["annotator"]].get(r["id"], ("", ""))
        if q1 in Q1:
            votes[r["id"]].append((r["annotator"], q1, q2 if q1 == "no" else ""))
        else:
            missing[r["annotator"]] += 1
    print(f"{len(sheets)} annotators, {len(votes)} claims with at least one answer")
    if missing:
        print(f"unanswered rows by annotator: {dict(missing)}")
    full = [i for i, v in votes.items() if len(v) >= 3]
    print(f"\nAgreement among annotators ({len(full)} claims with 3 answers)")
    print(f"   Fleiss kappa, grounded/unsupported: {_fleiss([[grounded(q) for _, q, _ in votes[i]] for i in full]):.2f}")
    print(f"   Fleiss kappa, yes/combining/no:     {_fleiss([[q for _, q, _ in votes[i]] for i in full]):.2f}")
    unan = sum(len({grounded(q) for _, q, _ in votes[i]}) == 1 for i in full)
    print(f"   unanimous on grounded/unsupported: {unan}/{len(full)}")

    def maj(i):  # majority verdict on grounded/unsupported (needs >= 2 agreeing votes)
        c = Counter(grounded(q) for _, q, _ in votes[i])
        g, n = c.most_common(1)[0]
        return g if n >= 2 and n > len(votes[i]) - n else ""
    M = {i: maj(i) for i in votes}
    audit_unsup = lambda i: key[i]["stratum"] in ("leakage", "not_in_kg", "linked", "vague")
    dec = [i for i in M if M[i]]
    tp = sum(audit_unsup(i) and M[i] == "unsupported" for i in dec)
    fp = sum(audit_unsup(i) and M[i] == "grounded" for i in dec)
    fn = sum(not audit_unsup(i) and M[i] == "unsupported" for i in dec)
    tn = sum(not audit_unsup(i) and M[i] == "grounded" for i in dec)
    print(f"\nAudit vs the annotators' majority ({len(dec)} claims with a majority)")
    print(f"   audit unsupported: majority agrees {tp}, majority says grounded {fp}")
    print(f"   audit grounded:    majority agrees {tn}, majority says unsupported {fn}")
    print(f"   agreement          {_wilson(tp + tn, len(dec))}")
    print(f"   precision of 'unsupported' {_wilson(tp, tp + fp)}")
    print(f"   recall of 'unsupported'    {_wilson(tp, tp + fn)}")

    print("\nBy audit stratum: majority on Q1, and Q2 votes among annotators who said Q1 = no")
    for st in PANEL:
        its = [i for i in dec if key[i]["stratum"] == st]
        if not its:
            continue
        q1 = Counter(M[i] for i in its)
        q2 = Counter(q2 for i in its for _, q, q2 in votes[i] if q == "no" and q2)
        print(f"   {st:10s} n={len(its):2d}  majority {dict(q1)}  Q2 votes {dict(q2)}")
    print("Read: 'linked' with Q2 mostly 'false' = real relation errors; mostly 'true' = confirmation too strict.")

    print("\nAudit vs majority by writer (verifier bias per writer)")
    for w in sorted({key[i]["writer"] for i in dec}):
        its = [i for i in dec if key[i]["writer"] == w]
        a_ = sum(audit_unsup(i) == (M[i] == "unsupported") for i in its)
        g_u = sum((not audit_unsup(i)) and M[i] == "unsupported" for i in its)
        u_g = sum(audit_unsup(i) and M[i] == "grounded" for i in its)
        print(f"   {w:46s} {a_}/{len(its)}   audit grounded/majority unsup {g_u}   audit unsup/majority grounded {u_g}")

    print("\nEach annotator vs the other two (low values flag careless or confused annotators)")
    for a in sorted(sheets):
        agree = n = 0
        for i, v in votes.items():
            mine = [q for x, q, _ in v if x == a]
            others = [grounded(q) for x, q, _ in v if x != a]
            if mine and len(others) == 2 and others[0] == others[1]:
                n += 1
                agree += grounded(mine[0]) == others[0]
        print(f"   {a}  {agree}/{n}")

    L = _read_sheet(hdir / "annotate_LLM") if (hdir / "annotate_LLM.csv").exists() else None
    if L:
        judge = (hdir / "annotate_LLM.judge.txt").read_text().strip()
        li = [i for i in dec if L.get(i, ("", ""))[0]]
        acc = sum(grounded(L[i][0]) == M[i] for i in li)
        print(f"\nLLM judge {judge} vs the majority: {_wilson(acc, len(li))}")
        print(f"   kappa (LLM vs majority, grounded/unsupported): "
              f"{kappa([grounded(L[i][0]) for i in li], [M[i] for i in li]):.2f}")
        lk = [i for i in li if key[i]["stratum"] == "linked" and M[i] == "unsupported"]
        if lk:
            hum = Counter(Counter(q2 for _, q, q2 in votes[i] if q == "no" and q2).most_common(1)[0][0]
                          for i in lk if any(q == "no" and q2 for _, q, q2 in votes[i]))
            llm = Counter(L[i][1] for i in lk)
            print(f"   'linked' claims judged unsupported: humans' Q2 {dict(hum)}   LLM's Q2 {dict(llm)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "judge", "score", "panel", "panel-score"])
    ap.add_argument("--judge", default="openrouter:google/gemini-3.8-flash")
    ap.add_argument("--openrouter-key-file")
    ap.add_argument("--config", default="experiments/config.json")
    ap.add_argument("--verifier", default="claude-haiku-5-5")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--annotators", type=int, default=15)
    ap.add_argument("--per-annotator", type=int, default=10)
    ap.add_argument("--per-claim", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    {"sample": cmd_sample, "judge": cmd_judge, "score": cmd_score, "panel": cmd_panel, "panel-score": cmd_panel_score}[args.cmd](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
