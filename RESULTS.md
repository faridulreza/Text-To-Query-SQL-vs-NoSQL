# SQL vs. MQL Generation with GPT-5.4 Models on SM3-Text-to-Query

**TL;DR: For the same natural-language questions over the same medical data, GPT-5.4-nano
generates correct SQL substantially more often than correct MQL (MongoDB Query Language) —
58.5% vs. 43.5% execution accuracy in the best (few-shot) setting. Without examples in the
prompt, the gap explodes: 48.0% vs. 18.4%. MQL is also ~23% slower to generate: its
JSON-heavy syntax (18.4% of output characters are braces, colons, quotes and `$` operators
vs. 1.3% for SQL) roughly doubles the output tokens per answer. A partial follow-up run with
the full-size GPT-5.4 nearly closes the language gap (81.6% SQL vs. 78.4% MQL) — model
capability buys back most of what the document model costs.**

This is a partial re-run of the [SM3-Text-to-Query benchmark](https://arxiv.org/abs/2411.05521)
(NeurIPS 2024) with a current-generation model. The original paper evaluated GPT-3.5-turbo-era
models; no results for newer models were available.

---

## Setup

### Models

| Model | Snapshot (from API responses) | Coverage | Calls |
|---|---|---|---|
| GPT-5.4-nano | `gpt-5.4-nano-2026-03-17` | main experiment: 3 prompt types × 1,300 questions × 2 languages | 7,800 |
| GPT-5.4 | `gpt-5.4-2026-03-05` | follow-up: few-shot only, partial (1,078 SQL / 1,018 MQL — API credits exhausted mid-run) | 2,096 |

Neither model spent reasoning tokens on any call (all `reasoning_tokens: 0` in the logs).

| | |
|---|---|
| Questions | 1,300 — stratified sample of the SM3 dev set (2,000), sampled by `question_type`, seed 42 (`data/train_dev/dev_1300.csv`) |
| Query languages | SQL → PostgreSQL 15 · MQL → MongoDB 6.0 |
| Prompt types | `schema_fewshots`, `schema_oneshot`, `schema_0shot` (schema always included) |
| Tokens | nano: 22.35M in / 0.52M out · full: 6.74M in / 0.13M out |
| Temperature | model default (GPT-5-family models reject non-default temperature) |
| Date | 2026-07-14 |

Both databases hold the same synthetic [Synthea](https://github.com/synthetichealth/synthea)
patient cohort (110 patients, ~271k linked records), loaded by this repo's Docker setup.
The relational side has 19 normalized tables; the MongoDB side embeds encounters, claims and
payer transitions as nested arrays inside patient documents.

### How correctness is measured (Execution Accuracy)

```mermaid
flowchart LR
    Q[1,300 questions] --> P["prompt<br/>(schema + 0/1/few examples)"]
    P --> M[gpt-5.4-nano]
    M --> GEN[generated query]
    GEN --> EXEC{execute}
    EXEC -->|SQL| PG[(PostgreSQL)]
    EXEC -->|MQL| MG[(MongoDB)]
    GT[ground-truth query] --> EXEC2{execute}
    EXEC2 --> PG
    EXEC2 --> MG
    PG --> CMP{result sets equal?}
    MG --> CMP
    CMP -->|yes| OK[correct]
    CMP -->|no / error| KO[incorrect]
```

A generated query is **correct** iff it executes without error *and* its result set equals the
ground-truth query's result set. Comparison is **value-based and order-insensitive** in both
languages: SQL rows and MongoDB documents are reduced to multisets of leaf values (column
names / document keys ignored, numbers rounded to 1e-6, MongoDB `ObjectId` artifacts dropped),
so neither language is penalized for column order or key naming. 40 of the 1,300 questions are
unanswerable by design; for those the correct answer is the literal refusal
*"No answer possible based on given input"* in both languages. All 1,260 answerable
ground-truth queries execute cleanly in both databases.

---

## Headline result: execution accuracy

```mermaid
xychart-beta
    title "Execution accuracy, % of 1,300 questions"
    x-axis ["few-shot", "one-shot", "zero-shot"]
    y-axis "correct (%)" 0 --> 70
    bar "SQL" [58.5, 51.3, 48.0]
    bar "MQL" [43.5, 36.5, 18.4]
```

| Prompt | SQL | MQL | Δ (SQL − MQL) |
|---|---|---|---|
| schema + few-shot | **58.5%** | **43.5%** | +15.0 pts |
| schema + one-shot | 51.3% | 36.5% | +14.8 pts |
| schema + zero-shot | 48.0% | 18.4% | +29.6 pts |

Bars are % of all 1,300 questions (unanswerable ones scored by the refusal rule). Restricting
to the 1,260 answerable questions changes nothing material: 57.5/50.6/47.0 (SQL) vs.
42.0/35.0/16.0 (MQL).

Two effects stack against MQL:

1. **MQL needs examples far more than SQL.** Going from zero-shot to few-shot buys SQL
   +10.5 points but buys MQL +25.1 points. SQL is close to its ceiling with schema alone;
   MQL without examples is barely usable.
2. **Even at its best, MQL stays ~15 points behind.** With identical information in the
   prompt, aggregation pipelines over nested documents are simply harder to get right than
   joins over normalized tables.

## Why MQL fails: validity vs. wrong answers

```mermaid
xychart-beta
    title "Queries that execute without error, %"
    x-axis ["few-shot", "one-shot", "zero-shot"]
    y-axis "valid (%)" 0 --> 100
    bar "SQL" [97.1, 97.2, 96.6]
    bar "MQL" [97.5, 95.2, 74.9]
```

SQL validity is flat (~97%) regardless of prompt. MQL validity collapses to **74.9%** at
zero-shot: 324 of 1,260 answerable generations fail outright — `SyntaxError` (unquoted nested
paths like `ENCOUNTERS.CODE`, prose mixed into queries), `MongoServerError` (invalid pipeline
stages), `TypeError` (calling methods that don't exist). One example per shot fixes most of
this (validity → 95.2%), which is the clearest evidence that the model's *syntactic* prior for
MongoDB's shell dialect is much weaker than for SQL.

But validity is not the whole story: at few-shot, both languages are ~97% valid, yet MQL is
still 15 points less *correct* — valid-but-wrong pipelines (wrong `$unwind` level, matching
before instead of after `$lookup`, aggregating over the wrong nesting) are the dominant MQL
failure mode once syntax is fixed.

## Where the gap comes from (per question class, few-shot)

```mermaid
xychart-beta
    title "Execution accuracy by class, few-shot prompt, %"
    x-axis ["patients", "providers", "imaging", "organizations", "claims_tx", "encounters", "medications", "payers", "procedures", "immunizations", "supplies"]
    y-axis "correct (%)" 0 --> 100
    bar "SQL" [82.6, 84.4, 84.2, 75.4, 72.7, 43.1, 50.0, 49.3, 42.4, 51.1, 35.6]
    bar "MQL" [77.1, 78.1, 78.4, 49.2, 60.6, 46.6, 13.8, 21.1, 21.2, 6.4, 6.7]
```

The pattern is structural. Classes whose data lives at the **top level of the patient document**
(patients, providers, imaging studies) score nearly the same in both languages. Classes that
require reaching into **deeply nested arrays** — medications, immunizations, supplies inside
`ENCOUNTERS`, payer transitions — crater in MQL (immunizations: 51.1% SQL vs. 6.4% MQL;
supplies: 35.6% vs. 6.7%) while remaining mid-range in SQL. In the relational schema every
entity is one join away; in the document schema the model must know *where* an entity was
embedded and unwind exactly the right path.

Refusal handling on the 40 unanswerable questions was good in both languages (few-shot: 87.5%
SQL, 90.0% MQL correctly refused).

## Bigger model, smaller gap: GPT-5.4 vs. GPT-5.4-nano

A follow-up run with the full-size **GPT-5.4** (`gpt-5.4-2026-03-05`), few-shot prompt only.
The run stopped early when API credits ran out — 1,078 SQL and 1,018 MQL questions completed.
To keep every number in this section directly comparable, **all four cells (both models ×
both languages) are evaluated on the identical first 1,018 questions**; the 60 extra SQL
generations are excluded here (nano's numbers therefore shift slightly vs. the full-set
table above).

```mermaid
xychart-beta
    title "Execution accuracy, few-shot, identical 1,018 questions, %"
    x-axis ["SQL", "MQL"]
    y-axis "correct (%)" 0 --> 100
    bar "gpt-5.4-nano" [58.4, 43.7]
    bar "gpt-5.4" [81.6, 78.4]
```

| Few-shot (n = 1,018) | nano | full GPT-5.4 | Δ |
|---|---|---|---|
| SQL execution accuracy | 58.4% | **81.6%** | +23.3 pts |
| MQL execution accuracy | 43.7% | **78.4%** | +34.7 pts |
| **SQL − MQL gap** | **14.6 pts** | **3.2 pts** | — |
| SQL valid | 97.0% | 98.7% | |
| MQL valid | 97.7% | 98.3% | |

Three observations:

1. **Model capability buys back most of what the document model costs.** The full model gains
   ~1.5× more on MQL (+34.7 pts) than on SQL (+23.3 pts), shrinking the SQL–MQL gap from 14.6
   to 3.2 points. The *hard part* of MQL — reasoning about where data is nested — is exactly
   what a stronger model improves at.
2. **The nested-array classes recover dramatically.** The classes that cratered for nano
   almost normalize under the full model (MQL, same subsets):
   payers 23% → **99%**, conditions 19% → **97%**, immunizations 5% → **55%**,
   supplies 6% → **50%**, medications 17% → **44%**, procedures 19% → **64%**.
3. **One regression: refusals.** On the 31 unanswerable questions in the subset the full
   model refuses *less* correctly than nano (SQL 71.0% vs. 83.9%; MQL 64.5% vs. 87.1%) —
   the stronger model is more inclined to attempt an answer where the benchmark expects
   *"No answer possible based on given input"*.

The latency/verbosity pattern from nano persists unchanged: GPT-5.4 averaged 1.39 s per SQL
call vs. 1.75 s per MQL call (+26%), with MQL answers at 99.5 output tokens vs. SQL's 31.2
(3.2×) — the JSON syntax tax is a property of the language, not the model.

### Cost of the follow-up run

| | SQL | MQL | total |
|---|---|---|---|
| Calls | 1,078 | 1,018 | 2,096 |
| Input tokens | 3.56M | 3.18M | 6.74M |
| Output tokens | 33.6k | 101.3k | 134.9k |
| Generation time | 25 min | 30 min | 55 min |

`cost = 6.74M × input_price + 0.135M × output_price` — at GPT-5-class list pricing
($1.25 / $10 per M) that is ≈ **$9.80**, versus ≈ **$1.30** for the *entire* 7,800-call nano
experiment at nano-class pricing ($0.05 / $0.40 per M). Plug in your actual per-million rates.
Roughly: the full model closed 80% of the language gap for ~7× the total spend.

Per-question verdicts: `data/results/{sql,mql}/EXP1/dev_1300/eval_{sql,mql}_gpt-5.4.csv`.

## Cost & latency (GPT-5.4-nano main run)

| | SQL | MQL |
|---|---|---|
| Input tokens (3 × 1,300 calls) | 12.14M | 10.21M |
| Output tokens | 162.5k | 356.2k |
| Avg output per call | 42 tok | 91 tok |
| Avg latency per call | 1.21 s | 1.49 s |
| p95 latency | 1.6 s | 2.2 s |

MQL answers are ~2.2× longer than SQL answers for the same question — aggregation pipelines
are verbose — so MQL is also the more expensive language to generate per query. Reasoning
tokens were 0 across all 7,800 calls.

### MQL generation is noticeably slower — and much of it is pure syntax

```mermaid
xychart-beta
    title "Avg output tokens and latency per call"
    x-axis ["SQL out (tok)", "MQL out (tok)", "SQL latency (ds)", "MQL latency (ds)"]
    y-axis "tokens / deciseconds" 0 --> 100
    bar [41.7, 91.3, 12.1, 14.9]
```

Across all 3,900 calls per language, MQL averaged **1.49 s** per query vs. **1.21 s** for SQL
(+23%), adding ~19 minutes of wall-clock time over the whole run (97 min vs. 78 min of pure
generation time). Since both languages answer the *same questions* over the *same data*, the
extra time is almost entirely extra output tokens — and a large share of those tokens carry
no semantic content. In the generated queries, **18.4% of all MQL characters are structural
syntax** — braces, brackets, colons, commas, double quotes, `$` operators — versus **1.3%**
for SQL:

```text
SQL:  SELECT count(*) FROM medications WHERE description = 'X'
MQL:  db.patients.aggregate([{$unwind:"$ENCOUNTERS"},{$unwind:"$ENCOUNTERS.MEDICATIONS"},
      {$match:{"ENCOUNTERS.MEDICATIONS.DESCRIPTION":"X"}},{$count:"count"}])
```

The document model taxes the LLM twice: it must reason about *where* data is nested (the
accuracy gap above), and it must serialize that reasoning through a JSON-heavy surface syntax
that roughly doubles the tokens per answer (the latency/cost gap here).

---

## Evidence & reproducibility

Every API call is logged. For each of the 6 runs, `data/results/{sql,mql}/EXP1/dev_1300/`
contains:

- `dev_1300_*_gpt-5.4-nano.csv` — question, raw model response, latency
- `log_*_gpt-5.4-nano.jsonl` — per call: UTC timestamp, OpenAI `response_id` (verifiable
  against the OpenAI usage dashboard), exact model snapshot (`gpt-5.4-nano-2026-03-17`),
  full token usage incl. reasoning breakdown, `finish_reason`
- `manifest_*_gpt-5.4-nano.json` — run provenance: git commit, exact CLI command,
  dataset size, python/openai versions
- `eval_{sql,mql}_gpt-5.4-nano.csv` — per-question verdict (valid / correct / error)
  produced by the execution-accuracy evaluation

To reproduce (databases via `docker compose up -d postgres postgres_orchestrator mongodb
mongodb_orchestrator`, venv from `requirements.txt`, `OPENAI_API_KEY` exported):

```bash
cd src/run_experiments
python run_llm_exp1.py --llm_models gpt-5.4-nano --datasets dev_1300 \
  --query_languages sql \
  --prompt_types prompt_schema_fewshots prompt_schema_oneshot prompt_schema_0shot
python run_llm_exp1.py --llm_models gpt-5.4-nano --datasets dev_1300 \
  --query_languages mql \
  --prompt_types prompt_schema_fewshots prompt_schema_oneshot prompt_schema_0shot
```

## Caveats

- Single model, single repetition per prompt (the original paper ran 3 repetitions;
  temperature is fixed to the model default, so variance between repetitions is low).
- 1,300-question stratified subset of the 2,000-question dev set, not the full set,
  and not the (non-public) test set.
- Value-based result comparison is slightly more lenient than exact-schema comparison;
  it is applied identically to both languages, so the SQL–MQL comparison is fair, but
  absolute numbers are not directly comparable to the paper's EA numbers.
- MQL executed via `mongosh` eval, matching how the benchmark's ground-truth MQL is written.

## Relation to the original SM3 results

The original paper evaluated 2024-era models (GPT-3.5-turbo, Llama3-8B/70B, Gemini) and found
SQL to be the strongest and MQL the weakest target language by a wide margin. Two years and
several model generations later, with a *small* current model, the absolute numbers are much
higher — but the paper's core finding stands unchanged: **query-language choice matters more
than prompt engineering; SQL remains the most reliable target language, and MQL the least,
for text-to-query over the same data.** (Original per-model result files are under
`data/results/`; note their EA was computed with the paper's evaluation scripts, so absolute
numbers are not 1:1 comparable with this re-run's value-based comparison.)
