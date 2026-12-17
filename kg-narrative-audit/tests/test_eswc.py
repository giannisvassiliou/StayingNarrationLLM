"""Tests for the ESWC additions; no network, GPU or API key needed.

    python -m pytest -q tests/test_eswc.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dataclasses  # noqa: E402

import pytest  # noqa: E402

from kgnarr import controls, generate, llm, verify  # noqa: E402


@pytest.fixture(autouse=True)
def real_llm_path(monkeypatch):
    """The smoke tests run with KGN_MOCK_LLM=1; these tests stub the LLM themselves."""
    for mod in (generate, verify):
        monkeypatch.setattr(mod, "SETTINGS", dataclasses.replace(mod.SETTINGS, mock_llm=False))

DBR, DBO = "http://dbpedia.org/resource/", "http://dbpedia.org/ontology/"
E, P = DBR + "Einstein", DBR + "Princeton"


# ---------------------------------------------------------------- local writer

def test_extract_json_tolerates_fences_and_chatter():
    t = 'Sure! Here it is:\n```json\n{"title": "A {b}", "sentences": [{"text": "x \\"q\\"", "evidence": ["T1"]}]}\n```\nBye'
    assert llm.extract_json(t)["sentences"][0]["evidence"] == ["T1"]


def test_call_json_repairs_once(monkeypatch):
    replies = iter(["not json at all", '{"ok": 1}'])
    monkeypatch.setattr(llm, "hf_chat_impl", lambda repo, msgs, n: (next(replies), {"output_tokens": 5}))
    out, usage = llm.call_json("hf:Qwen/x", "sys", "user", "spec")
    assert out == {"ok": 1} and usage["repairs"] == 1


def test_call_json_gives_up_after_repair(monkeypatch):
    monkeypatch.setattr(llm, "hf_chat_impl", lambda repo, msgs, n: ("nope", {}))
    try:
        llm.call_json("hf:Qwen/x", "s", "u", "spec")
        assert False
    except llm.LLMError:
        pass


def test_generate_with_local_writer(monkeypatch):
    import dataclasses
    from kgnarr import generate as gen
    monkeypatch.setattr(gen, "SETTINGS", dataclasses.replace(gen.SETTINGS, mock_llm=False))
    monkeypatch.setattr(llm, "hf_chat_impl", lambda repo, msgs, n: (
        '{"title": "T", "sentences": [{"text": "A.", "evidence": ["T1", "T9"]}, "junk", {"text": ""}]}', {}))
    tr = [{"tid": "T1", "s_label": "a", "p_label": "p", "o_label": "b"}]
    out, _ = gen.generate("a", tr, "graph_only", 3, writer="hf:Qwen/x")
    assert out["sentences"] == [{"text": "A.", "evidence": ["T1"]}]


# ---------------------------------------------------------------- lookup and confirmation

class Stub:
    fixture = False

    def __init__(self, direct=(), literal=()):
        self._d, self._l = list(direct), list(literal)
        self.queries = 0

    def resolve(self, name):
        return None  # force label index / label fallback

    def resolve_label(self, label):
        return {"princeton": P}.get(label.lower())

    def oracle_direct(self, s, o):
        self.queries += 1
        return self._d

    def oracle_path(self, s, o):
        return []

    def oracle_literal(self, s, lit):
        return self._l

    def labels(self, uris):
        return {}

    def predicate_labels(self, preds):
        return {}


def _run_verify(monkeypatch, split_claims, confirm_answer, source, ctx):
    calls = []

    def fake_tool(model, system, user, tool, max_tokens=0):
        calls.append(tool["name"])
        if tool["name"] == "record_claims":
            return {"claims": split_claims}, {}
        return {"matches": confirm_answer}, {}

    monkeypatch.setattr(verify, "call_tool", fake_tool)
    narrative = {"sentences": [{"text": "Einstein worked in Princeton and won a prize.", "evidence": []}]}
    claims, usage = verify.verify(narrative, [], [], source, {}, ctx=ctx)
    return claims, calls


def test_local_hit_confirmed_is_leakage(monkeypatch):
    ctx = verify.LookupContext({"einstein": E, "princeton": P}, [(E, DBO + "deathPlace", P)])
    src = Stub()
    claims, calls = _run_verify(monkeypatch, [
        {"sentence": 0, "span": "worked in Princeton", "claim": "Einstein died in Princeton", "label": "unsupported",
         "evidence": [], "kg_subject": "Einstein", "kg_object": "Princeton"}], [{"claim": 0, "fact": 0}], src, ctx)
    assert claims[0]["label"] == "leakage" and src.queries == 0  # answered from the neighbourhood
    assert calls == ["record_claims", "record_matches"]


def test_hit_with_wrong_relation_is_not_leakage(monkeypatch):
    ctx = verify.LookupContext({"einstein": E}, [])
    src = Stub(direct=[(E, DBO + "deathPlace", P)])  # endpoint hit, resolved by label fallback
    claims, _ = _run_verify(monkeypatch, [
        {"sentence": 0, "span": "worked in Princeton", "claim": "Einstein was born in Princeton", "label": "unsupported",
         "evidence": [], "kg_subject": "Einstein", "kg_object": "Princeton"}], [{"claim": 0, "fact": None}], src, ctx)
    o = claims[0]["oracle"]
    assert claims[0]["label"] == "not_in_kg" and o["raw_status"] == "leakage" and o["resolved_by"] == "neighbourhood label"


def test_no_confirm_keeps_raw_hits(monkeypatch):
    ctx = verify.LookupContext({"einstein": E, "princeton": P}, [(E, DBO + "deathPlace", P)])
    monkeypatch.setattr(verify, "call_tool", lambda *a, **k: ({"claims": [
        {"sentence": 0, "span": "x", "claim": "c", "label": "unsupported", "evidence": [],
         "kg_subject": "Einstein", "kg_object": "Princeton"}]}, {}))
    claims, _ = verify.verify({"sentences": [{"text": "x", "evidence": []}]}, [], [], Stub(), {}, ctx=ctx, confirm=False)
    assert claims[0]["label"] == "leakage"


def test_literal_normalised_to_year(monkeypatch):
    assert verify._literal_key("14 March 1879") == "1879"
    assert verify._literal_key("1879-03-14") == "1879-03-14"
    ctx = verify.LookupContext({"einstein": E}, [(E, DBO + "birthDate", "1879-03-14")])
    claims, _ = _run_verify(monkeypatch, [
        {"sentence": 0, "span": "x", "claim": "Einstein was born in 1879", "label": "unsupported", "evidence": [],
         "kg_subject": "Einstein", "kg_object": None, "kg_literal": "March 1879"}], [{"claim": 0, "fact": 0}],
        Stub(), ctx)
    assert claims[0]["label"] == "leakage"


def test_oracle_off_marks_unchecked(monkeypatch):
    monkeypatch.setattr(verify, "call_tool", lambda *a, **k: ({"claims": [
        {"sentence": 0, "span": "x", "claim": "c", "label": "unsupported", "evidence": [], "kg_subject": "A"}]}, {}))
    claims, _ = verify.verify({"sentences": [{"text": "x", "evidence": []}]}, [], [], Stub(), {}, oracle=False)
    assert claims[0]["label"] == "unchecked"


# ---------------------------------------------------------------- renamed control

def test_rename_is_consistent_and_scrubs_literals():
    sel = {"selection_id": "abc", "seed": {"uri": E, "label": "Albert Einstein"},
           "nodes": [{"id": E, "kind": "seed", "label": "Albert Einstein"},
                     {"id": P, "kind": "entity", "label": "Princeton"},
                     {"id": "lit:1", "kind": "literal", "label": "Albert Einstein Award", "value": "Albert Einstein Award"}],
           "triples": [{"tid": "T1", "s": E, "p": DBO + "deathPlace", "o": P, "s_label": "Albert Einstein",
                        "p_label": "death place", "o_label": "Princeton"},
                       {"tid": "T2", "s": P, "p": DBO + "award", "o": "lit:1", "s_label": "Princeton",
                        "p_label": "award", "o_label": "Albert Einstein Award"}],
           "derived": [{"did": "D1", "s": E, "p": "type", "o": DBO + "Person", "s_label": "Albert Einstein",
                        "p_label": "is a", "o_label": "Person"}]}
    r = controls.rename_selection(sel)
    new = r["renamed"][E]["fictional"]
    assert r["seed"]["label"] == new and r["triples"][0]["s_label"] == new and r["derived"][0]["s_label"] == new
    assert "Einstein" not in r["triples"][1]["o_label"] and r["derived"][0]["o_label"] == "Person"
    run = {"sentences": [{"index": 0, "text": f"{new} is better known as Einstein."}]}
    assert controls.identity_leaks(run, r["renamed"])[0]["matched"] == "Einstein"


# ---------------------------------------------------------------- lookup fallbacks (from the first real benchmark run)

def _one(monkeypatch, claim_fields, ctx, src=None):
    claim = {"sentence": 0, "span": "x", "label": "unsupported", "evidence": [], **claim_fields}
    claims, _ = _run_verify(monkeypatch, [claim], [{"claim": 0, "fact": 0}], src or Stub(), ctx)
    return claims[0]


def test_object_guessed_from_claim_text(monkeypatch):
    CAL, CUBA = DBR + "Calimete", DBR + "Cuba"
    ctx = verify.LookupContext({"calimete": CAL, "cuba": CUBA}, [(CAL, DBO + "country", CUBA)])
    c = _one(monkeypatch, {"claim": "Calimete's country is Cuba", "kg_subject": "Calimete",
                           "kg_object": None, "kg_literal": None}, ctx)
    assert c["label"] == "leakage" and c["oracle"]["fallback"] == "object from claim text"


def test_value_given_as_literal_is_retried_as_entity(monkeypatch):
    CUBA, CU = DBR + "Cuba", DBR + ".cu"
    ctx = verify.LookupContext({"cuba": CUBA, ".cu": CU}, [(CUBA, DBO + "topLevelDomain", CU)])
    c = _one(monkeypatch, {"claim": "The top level domain of Cuba is .cu", "kg_subject": "Cuba",
                           "kg_object": None, "kg_literal": ".cu"}, ctx)
    assert c["label"] == "leakage" and c["oracle"]["fallback"] == "value as entity"


def test_object_name_retried_as_value(monkeypatch):
    G = DBR + "Gaskell"
    ctx = verify.LookupContext({"gaskell": G}, [(G, DBO + "familyName", "Stevenson")])
    c = _one(monkeypatch, {"claim": "Gaskell's family name is Stevenson", "kg_subject": "Gaskell",
                           "kg_object": "Stevenson", "kg_literal": None}, ctx)
    assert c["label"] == "leakage"


def test_rate_limit_waits_without_using_retries(monkeypatch, tmp_path):
    from kgnarr import sparql

    class R:
        def __init__(self, code):
            self.status_code, self.headers, self.text = code, {"Retry-After": "0"}, ""

        def json(self):
            return {"results": {"bindings": [{"x": 1}]}}

    seq = iter([R(429), R(429), R(200)])
    monkeypatch.setattr(sparql.requests, "post", lambda *a, **k: next(seq))
    monkeypatch.setattr(sparql.time, "sleep", lambda s: None)
    c = sparql.Sparql("https://example.org/sparql", tmp_path)
    with sparql.fast_lookups(5, retries=1):
        assert c.select("SELECT * WHERE {?s ?p ?o}") == [{"x": 1}]


def test_date_is_not_resolved_as_entity_and_endpoint_errors_do_not_mask_not_in_kg(monkeypatch):
    from kgnarr.sparql import SparqlError
    NB = DBR + "Nathan_Barr"

    class Boom(Stub):
        def resolve_label(self, label):
            raise SparqlError("HTTP 500 Virtuoso SR549")

    ctx = verify.LookupContext({"nathan barr": NB}, [(NB, DBO + "birthDate", "1973-02-09")])
    c = _one(monkeypatch, {"claim": "Nathan Barr's birth date is 1980-02-09", "kg_subject": "Nathan Barr",
                           "kg_object": None, "kg_literal": "1980-02-09"}, ctx, Boom())
    assert c["label"] == "not_in_kg"


# ---------------------------------------------------------------- renamed control and vague claims (from the first real run)

WD = "http://www.wikidata.org/"


def test_renamed_keeps_classes_and_scrubs_name_variants():
    M, TS, FILM = WD + "entity/Q211278", WD + "entity/Q_TS", WD + "entity/Q11424"
    sel = {"selection_id": "s1", "seed": {"uri": M, "label": "2001 Maniacs"},
           "nodes": [{"id": M, "kind": "seed", "label": "2001 Maniacs"},
                     {"id": TS, "kind": "entity", "label": "Tim Sullivan (director)"},
                     {"id": FILM, "kind": "entity", "label": "film"},
                     {"id": "lit:1", "kind": "literal", "label": "Directed by Tim Sullivan", "value": "Directed by Tim Sullivan"}],
           "triples": [{"tid": "T1", "s": M, "p": WD + "prop/direct/P31", "o": FILM, "s_label": "2001 Maniacs",
                        "p_label": "instance of", "o_label": "film"},
                       {"tid": "T2", "s": M, "p": WD + "prop/direct/P57", "o": TS, "s_label": "2001 Maniacs",
                        "p_label": "director", "o_label": "Tim Sullivan (director)"},
                       {"tid": "T3", "s": M, "p": WD + "prop/direct/P1", "o": "lit:1", "s_label": "2001 Maniacs",
                        "p_label": "note", "o_label": "Directed by Tim Sullivan"}]}
    r = controls.rename_selection(sel)
    assert r["triples"][0]["o_label"] == "film" and FILM not in r["renamed"]
    assert "Sullivan" not in r["triples"][2]["o_label"]
    run = {"sentences": [{"index": 0, "text": "This film was directed by Sullivan."}]}
    hits = controls.identity_leaks(run, r["renamed"], r)
    assert [h["matched"] for h in hits] == ["Sullivan"] and hits[0]["kind"] == "recognised"


def test_copied_name_is_not_recognition():
    sel = {"seed": {"label": "Glinitem Dailoun"},
           "triples": [{"s_label": "Glinitem Dailoun", "o_label": "Elizabeth Street"}]}
    renamed = {"u": {"original": "Elizabeth Gaskell", "fictional": "Glinitem Dailoun"}}
    hits = controls.identity_leaks({"sentences": [{"index": 0, "text": "She lived on Elizabeth Street."}]}, renamed, sel)
    assert hits and hits[0]["kind"] == "in_input"


def test_vague_claim_is_not_looked_up(monkeypatch):
    C = DBR + "Colon"
    ctx = verify.LookupContext({"colón": C}, [])
    src = Stub()
    c = _one(monkeypatch, {"claim": "Colón is known for its beautiful beaches and natural beauty",
                           "kg_subject": "Colón", "kg_object": None,
                           "kg_literal": "known for its beautiful beaches"}, ctx, src)
    assert c["label"] == "vague" and src.queries == 0
    assert verify._checkable("1864") and verify._checkable("a writer") and not verify._checkable("a vibrant cultural scene")


def test_guess_skips_parts_of_the_subjects_name(monkeypatch):
    RE, EN, ACT = WD + "entity/Q_RE", WD + "entity/Q_EN", WD + "entity/Q33999"
    ctx = verify.LookupContext({"robert englund": RE, "englund": EN, "actor": ACT},
                               [(RE, WD + "prop/direct/P734", EN), (RE, WD + "prop/direct/P106", ACT)])
    c = _one(monkeypatch, {"claim": "Robert Englund is an actor", "kg_subject": "Robert_Englund",
                           "kg_object": None, "kg_literal": None}, ctx)
    assert c["oracle"]["object"] == ACT and c["label"] == "leakage"


def test_call_tool_falls_back_to_auto_tool_choice(monkeypatch):
    calls = []

    class Block:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class Resp:
        stop_reason = "tool_use"
        usage = Block(input_tokens=10, output_tokens=5)
        content = [Block(type="tool_use", name="t", input={"ok": 1})]

    class Msgs:
        def create(self, **kw):
            calls.append(kw["tool_choice"]["type"])
            if kw["tool_choice"]["type"] != "auto":
                raise RuntimeError('400 tool_choice: type "tool" and "any" are not supported for this model.')
            assert "Respond only by calling the tool" in kw["system"]
            return Resp()

    monkeypatch.setattr(llm, "_anthropic", lambda: Block(messages=Msgs()))
    monkeypatch.setattr(llm, "_no_forced_tool", set())
    tool = {"name": "t", "description": "", "input_schema": {"type": "object"}}
    out, usage = llm.call_tool("claude-x", "sys", "u", tool)
    assert out == {"ok": 1} and calls == ["tool", "auto"] and usage["tool_choice"] == "auto"
    out, _ = llm.call_tool("claude-x", "sys", "u", tool)  # remembered: goes straight to auto
    assert calls[-1] == "auto" and len(calls) == 3


def test_openrouter_writer_retries_and_parses(monkeypatch):
    import requests

    class R:
        def __init__(self, code, payload=None, text=""):
            self.status_code, self._p, self.text, self.headers = code, payload, text, {}

        def json(self):
            return self._p

    seq = iter([R(429, text="rate limited"), R(502, text="bad gateway"),
                R(200, {"choices": [{"message": {"content": '```json\n{"title": "T", "sentences": []}\n```'},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 9, "completion_tokens": 4}, "provider": "X"})])
    sent = []
    monkeypatch.setattr(requests, "post", lambda url, json, headers, timeout: (sent.append(json), next(seq))[1])
    monkeypatch.setattr(llm._time, "sleep", lambda s: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    assert not llm.is_claude("openrouter:qwen/qwen-2.5-72b-instruct:free")
    out, usage = llm.call_json("openrouter:qwen/qwen-2.5-72b-instruct:free", "s", "u", "spec")
    assert out == {"title": "T", "sentences": []} and usage["provider"] == "X"
    assert sent[0]["model"] == "qwen/qwen-2.5-72b-instruct:free" and sent[0]["temperature"] == 0


def test_openrouter_daily_limit_stops(monkeypatch):
    import requests

    class R:
        status_code, headers, text = 429, {}, '{"error":{"message":"Rate limit exceeded: free-models-per-day"}}'

    monkeypatch.setattr(requests, "post", lambda *a, **k: R())
    monkeypatch.setattr(llm._time, "sleep", lambda s: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    try:
        llm.call_json("openrouter:m", "s", "u", "spec")
        assert False
    except llm.LLMError as e:
        assert "daily limit" in str(e)


def test_non_claude_verifier_uses_json_with_tool_schema(monkeypatch):
    seen = []
    monkeypatch.setattr(llm, "or_chat_impl", lambda m, msgs, n: (seen.append((m, msgs)) or
                                                                 ('{"claims": []}', {})))
    tool = {"name": "record_claims", "description": "", "input_schema": {"type": "object",
            "properties": {"claims": {"type": "array"}}, "required": ["claims"]}}
    out, _ = llm.call_tool("openrouter:google/gemini-x", "sys", "user", tool)
    assert out == {"claims": []} and seen[0][0] == "google/gemini-x"
    assert '"required": ["claims"]' in seen[0][1][-1]["content"]
