# Auditing what language models add when they narrate knowledge graphs

Code, prompts and data for the paper *Memory or Invention? Auditing What Language Models Add When They Narrate Knowledge Graphs* (under double-anonymous review).

A writer model receives a selection of triples around a seed entity in DBpedia or Wikidata and writes a short narrative. The audit splits the narrative into atomic claims, grounds each one on the supplied triples or on their RDFS and containment closure, and looks up every unsupported claim in the full graph. A lookup hit counts only if the fact found states the claim's relation. Each claim gets one label:

| label | meaning |
|---|---|
| `supported` | stated by a supplied triple |
| `derived` | stated by a triple derived by RDFS or containment rules |
| `entailed` | follows from combining supplied or derived triples |
| `glue` | connective wording, no factual content |
| `leakage` | not supplied, but stated elsewhere in the graph |
| `not_in_kg` | not supplied and not in the graph (the lookup records whether the two entities are linked by another relation) |
| `vague` | names no object or value that a graph could hold |
| `unchecked` | the lookup failed |

The last four are *unsupported*.

## Repository layout

```
kgnarr/                  the audit library
  sources/               DBpedia and Wikidata endpoints (SPARQL)
  selectors.py           triple selection: connected-random, ppr, connected-diverse
  generate.py            writer prompts (graph_only, plain, closed_book)
  reasoner.py            RDFS (rdfs2/3/7/9) and containment closure
  verify.py              claim splitting, grounding, full-graph lookup, relation confirmation
  controls.py            renamed-entity control and identity-leak check
  synth.py               label-known benchmark generated from the graph
  llm.py                 model back-ends: Claude API, OpenRouter, local Hugging Face
  sparql.py              SPARQL client with on-disk cache and rate limiting
experiments/
  config.json            grid used in the paper
  sample_seeds.py        seed sampling (4 classes x 3 popularity bands)
  run_grid.py            prepare / generate / audit / synth / swapcheck
  analyze.py             tables and GEE models of the paper
  checks.py              robustness checks (per-narrative rates, popularity x renaming, knowledge covariate, linked claims)
  human_sample.py        human validation: sampling, annotation sheets, scoring
tests/                   unit tests (no network, no API calls)
```

## Install

Python 3.10 or later.

```bash
pip install -r requirements.txt
```

`torch`, `transformers` and `accelerate` are needed only for local writers (`hf:<repo>`), which need a GPU.

API keys are read from files, never from the command line or the code:

```bash
echo "<your Anthropic key>"  > key.txt            && chmod 600 key.txt
echo "<your OpenRouter key>" > openrouter_key.txt && chmod 600 openrouter_key.txt
```

Do not commit these files.

Wikimedia asks for a descriptive User-Agent. The default is `kg-narrative-audit/1.0`; you can add your contact details:

```bash
export KGN_USER_AGENT="kg-narrative-audit/1.0 (you@example.org)"
```

## Models

Model names select the back-end:

| prefix | back-end | example |
|---|---|---|
| `claude-...` | Anthropic API (`--key-file`) | `claude-sonnet-5`, `claude-haiku-5-5` |
| `openrouter:` | OpenRouter (`--openrouter-key-file`) | `openrouter:qwen/qwen-2.5-72b-instruct` |
| `hf:` | local Hugging Face model, greedy decoding | `hf:Qwen/Qwen2.5-7B-Instruct` |

Optional settings for OpenRouter: `KGN_OPENROUTER_PROVIDER` pins a provider (e.g. `DeepInfra`), and `KGN_OPENROUTER_REASONING=low` limits reasoning tokens for reasoning models.

## Reproducing the paper

```bash
C=experiments/config.json

# 1. seeds: 36 entities, 4 classes x 3 popularity bands x 3, fixed RNG
python experiments/sample_seeds.py --per-cell 3 --pool 400 --rng 20261127 --out experiments/seeds.tsv

# 2. subgraphs, selections, renamed copies and the benchmark 
python experiments/run_grid.py prepare --config $C

# 3. narratives, four writers (resumable; add --retry-failed to redo failures)
python experiments/run_grid.py generate --config $C --writer hf:Qwen/Qwen2.5-7B-Instruct
KGN_OPENROUTER_PROVIDER=DeepInfra \
python experiments/run_grid.py generate --config $C --writer openrouter:qwen/qwen-2.5-72b-instruct --openrouter-key-file openrouter_key.txt
python experiments/run_grid.py generate --config $C --writer openrouter:meta-llama/llama-3.3-70b-instruct --openrouter-key-file openrouter_key.txt
python experiments/run_grid.py generate --config $C --writer claude-sonnet-5 --key-file key.txt

# 4. audit every narrative with the low-cost verifier
python experiments/run_grid.py audit --config $C --verifier claude-haiku-5-5 --workers 4 --key-file key.txt

# 5. benchmark: template, paraphrased, ablations, reference verifiers
python experiments/run_grid.py swapcheck --config $C --judge hf:Qwen/Qwen2.5-7B-Instruct
python experiments/run_grid.py synth --config $C --verifier claude-haiku-5-5 --key-file key.txt
python experiments/run_grid.py synth --config $C --verifier claude-haiku-5-5 --key-file key.txt --paraphraser hf:Qwen/Qwen2.5-7B-Instruct
python experiments/run_grid.py synth --config $C --verifier claude-haiku-5-5 --key-file key.txt --no-confirm
python experiments/run_grid.py synth --config $C --verifier claude-haiku-5-5 --key-file key.txt --no-lookup
python experiments/run_grid.py synth --config $C --verifier claude-sonnet-5-5 --key-file key.txt
python experiments/run_grid.py synth --config $C --verifier claude-sonnet-5 --key-file key.txt
KGN_OPENROUTER_REASONING=low \
python experiments/run_grid.py synth --config $C --verifier openrouter:google/gemini-3.8-flash --openrouter-key-file openrouter_key.txt

# 6. cross-vendor re-audit of the graph-only narratives on the connected-diverse selection
KGN_OPENROUTER_REASONING=low \
python experiments/run_grid.py audit --config $C --verifier openrouter:google/gemini-3.8-flash \
    --conditions connected-diverse__graph_only --openrouter-key-file openrouter_key.txt

# 7. tables, models and robustness checks
mkdir -p exp/analysis
python experiments/analyze.py --config $C --verifier claude-haiku-5-5 > exp/analysis/summary.txt
python experiments/analyze.py --config $C --verifier openrouter:google/gemini-3.8-flash > exp/analysis/summary_gemini.txt
python experiments/checks.py --config $C               > exp/analysis/checks.txt
python experiments/checks.py --memory    --config $C   > exp/analysis/memory.txt
python experiments/checks.py --knowledge --config $C   > exp/analysis/knowledge.txt
python experiments/checks.py --linked    --config $C   > exp/analysis/linked.txt
```

Outputs go to `exp/`:

```
exp/selections/<kg>/<seed>/<selector>.json                    selected triples (and renamed.json)
exp/synth/<kg>/<seed>.json                                    benchmark sentences with gold labels
exp/gen/<writer>/<kg>/<seed>/<condition>.json                 narratives
exp/audit/<verifier>/confirm/<writer>/<kg>/<seed>/<cond>.json claim-level audits
exp/synth_audit/<verifier>/<variant>/<kg>/<seed>.json         benchmark audits
exp/manifest.json                                             hashes of all frozen inputs
exp/analysis/                                                 tables and models
```

All SPARQL results are cached on disk, so a rerun issues no new queries for queries already answered. The endpoints change over time, so a run against them today can differ from ours; the cache and `exp/manifest.json` released with the data record what we queried.

## Human validation

Fifteen annotators judged 50 claims, ten each, so that every claim has three judgements. The sheets show the supplied triples, the sentence and the claim, never the audit's label or the writer.

```bash
# stratified sample of 200 audited claims and a hidden key (exp/human/key.csv)
python experiments/human_sample.py sample --config $C --n 200
# optional LLM judge on the same claims
KGN_OPENROUTER_REASONING=low \
python experiments/human_sample.py judge --config $C --judge openrouter:google/gemini-3.8-flash --openrouter-key-file openrouter_key.txt
# 50 of them for 15 annotators, 10 each, 3 per claim: one workbook, one tab per annotator
python experiments/human_sample.py panel --config $C
# after annotation: agreement, audit vs majority, per stratum and per writer
python experiments/human_sample.py panel-score --config $C
```

Annotators should not see `key.csv` or `assignment.csv`.

## Tests

```bash
python -m pytest -q tests
```

The tests use mocked models and fixtures and make no network or API calls.

## Cost

\[TODO: total API cost of the full grid, Anthropic and OpenRouter.\]

## License

\[TODO: e.g. MIT for code, CC BY 4.0 for data.\]
