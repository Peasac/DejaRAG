# DeltaQuery

**Dependency-aware incremental retrieval for evolving questions.** A Python research
prototype that compiles a question into a DAG of retrieval operators, and when the user
revises the question ("replace Azure with GCP", "only RPO of zero", "also compare pricing")
reuses only the evidence that is provably still valid: correct under source updates,
permission revocations and freshness limits.

Status: research prototype, evaluated on a synthetic benchmark and on real SEC 10-K filings;
nothing here claims novelty. Full design and decision log: [`project.md`](project.md).

## Results on real SEC filings (DeltaBench-EDGAR)

A benchmark built here from public 10-K filings: 33 companies across sectors, two fiscal years
each (the newer 10-K is a real source update), split into sections that can be revoked, with
gold passages located by the filers' own XBRL tags. 200 revision sequences; held-out test
split of 100 sequences / 507 turns, 3 trials ([report](results/deltabench/report-edgar-20261201T050757Z-3ee9cd.md)).

| | DeltaQuery | version-aware exact cache | exact cache | semantic cache |
|---|---:|---:|---:|---:|
| Turns citing stale or revoked text | **0%** | 24% | 46% | 31% |
| Retrieval ops vs DeltaQuery | 1.00x | 0.89x | 0.70x | 1.12x |

Same conclusions as the synthetic benchmark: reuse is safe (caches served a revoked section on
every revocation turn), it costs 0.59x the retrieval of re-running everything, and it does
**not** beat a version-aware exact cache on cost (1.12x).

Retrieval on 10-K tables was the weak point (many rows mean the same thing: segment, prior-year,
quarterly revenue). Changes, measured on the test companies (share of company x metric slots
found, same for every correct system). The rerank was selected on dev companies under a
pre-registered rule; **dropping the context prefix was not**: it was chosen from an ablation on
the test companies, so rows 3-4 are not fully held out:

| change | slot recall |
|---|---:|
| BM25 + hashing embedder, context prefix on table rows | 0.435 |
| bge-m3 embedder | 0.451 |
| no context prefix (it diluted rows) | 0.609 |
| 30 candidates + deterministic row-label rerank (e.g. "Total net sales") | **0.822** |

Reuse results are unchanged at every step (0 stale turns; 0.59x full, 1.12x exact cache).

**End to end** (local qwen3.5:4b compiles typed messages and answers from the evidence; first
run: 20 test sequences, 99 turns): the compiler got **99/99** intents right. With structured answers
(one value per company x metric, each kept only if it appears in the passage it cites),
**42%** of slots get exactly the reported figure (mean over turns; 39% pooled over slots).
Free-text answers looked better under a
lenient check (the figure appears somewhere: 60%) because the model lists every year's column.
Of all slots: a valid number from another row 25%, nothing stated 22%, the right row but
another year's column 15%. Known defect in this run: the answerer was shown at most 12 passages
while the planner supplies 5 per slot, so larger questions lost evidence (a value was stated for
97% of slots in 2-slot turns, 64% in 4-slot turns).

Two changes, selected on dev companies under a pre-registered rule (up to 40 passages instead of
12; each table's column-header row shown to the model, never used to validate a value), then run
once on 20 other test sequences (107 turns, 323 slots; compiler 107/107). Pooled over slots:

| | exact figure | any value stated |
|---|---:|---:|
| before (12 passages) | 0.372 | 0.731 |
| 40 passages + column headers | **0.635** | 0.879 |

Per turn: 0.425 -> 0.656. These are new questions about the same test companies, one run each,
on a corpus whose no-prefix choice was made on test. About 24% of slots still get a wrong value
and 12% none. These settings are now the defaults of the EDGAR end-to-end benchmark (not of the
library, whose cap stays 12 for small model contexts). Answers report `evidence_dropped`, so a
capped answer is never silent.

## Results (DeltaBench-synth, 300 revision sequences, 1,507 turns)

| Question | Result |
|---|---|
| Is reuse safe? | **Yes.** 0 turns cite stale or revoked evidence, versus 19–33% of turns for caches that ignore source versions or permissions. |
| Does it beat exact operator caching on cost? | **No (pre-stated go/no-go).** About 1.09× the retrieval ops of a version-aware exact cache; the difference is the work needed to *not* serve revoked documents. |
| Does it save work vs re-running everything? | Yes: 0.56× the retrieval ops of full re-execution. |
| Does evidence sufficiency help? | With adequate base retrieval: 29–40% less retrieval on constraint revisions at matched recall (held-out split, pre-registered selection). With weak base retrieval it trades recall for cost. |
| Can a local 4B LLM compile revisions reliably? | With deterministic grounding (a change is accepted only if the message names it): plan match 0.71 → **0.96** on 206 turns over 40 providers; after one more pre-registered rule, **201/201** on a fresh, unseen sequence seed (ungrounded: 0.71). The model is skipped on neutral follow-ups. On messages reworded by a different LLM (67 turns): 0.94 grounded vs 0.61 ungrounded; the one failure is an anaphoric swap ("change that to X"). The keyword lists match the benchmark's templates, and the reworded set barely varies topic words, so robustness to real user phrasing is still only partly measured. Retrieval is ~0.1% of turn time end to end. |

Reports: [`results/deltabench/`](results/deltabench/). Methodology: dev/test split by provider
family, repeated trials, bootstrap confidence intervals, ablations for each design choice,
and a planner change selected under a pre-registered rule.

## How it works

- **Content-addressed signatures** over operator, canonical parameters, input artifact
  hashes, snapshot/index/model versions and an access fingerprint. Equivalence is never
  inferred from embedding similarity.
- **Conservative reuse validation**: a signature hit only proposes reuse; a validator
  re-checks scope, versions, inputs, revocations and freshness. Fails closed on access.
- **Precise invalidation**: a revocation invalidates only nodes whose candidate domain
  contains the revoked source (checked against full re-execution in tests).
- **Evidence sufficiency**: deterministic claim extraction gates targeted retrieval;
  hedged statements never count as coverage.
- **LLM boundary**: the model only proposes a schema-constrained intent (each change is grounded against the message) and cited answer
  sentences; plans, edges and authorization never come from model output. Every answer
  sentence must cite verified source spans, or the system abstains.
- **Epochs**: a superseded request can never commit, even if its work ignores cancellation;
  its in-flight LLM call is aborted (the next question no longer waits behind it: 2.7 s vs 39.9 s).

Stack: Python 3.11+, asyncio, Pydantic v2, SQLite, BM25 + dense retrieval, FastAPI, Next.js
trace UI, local models via Ollama. 149 tests, including mutation-checked safety properties.
Topics, attributes and their keyword/query/claim patterns are a `Domain` config (`deltaquery/domain.py`).

## Commands

```
uv run pytest                                          # offline suite (no network)
uv run pytest -m live                                  # against local Ollama (qwen3.5:4b)
uv run python -m deltaquery.eval oracle --planner C    # benchmark, oracle-intent track
uv run python -m deltaquery.eval e2e --n 10            # end-to-end track (local LLM)
```

Trace UI (local development only; the API's X-Principal header is placeholder auth):

```
uv run python -m deltaquery.api --corpus tests/fixtures/corpus.json --grant alice:demo --entities aws,azure,gcp
cd web && npm install && npm run dev     # http://localhost:3000, proxies /api -> 127.0.0.1:8000
```

## Limitations

One real-data benchmark, built here (FinanceBench requested as an independent check); placeholder
authentication; the in-process cache is per process.
