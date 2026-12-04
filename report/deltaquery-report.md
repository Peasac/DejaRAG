# Incremental Retrieval for Revised Questions: Exact Reuse, Permission Changes, and Three Negative Results

*Technical report, December 2026. Code, data builders, raw logs and the full decision log:
<https://github.com/Peasac/DeltaQuery> (`project.md` records every pre-registration before its run).*

## Abstract

Users of retrieval-augmented generation (RAG) systems revise their questions: they swap one
company for another, add a constraint, or ask again after the documents have changed. A system
that searches everything again on each revision repeats most of its work. A system that caches
results can serve text that is outdated or that the user may no longer read. We built
DeltaQuery, a runtime that compiles each question into a graph of retrieval steps, fingerprints
each step over its inputs, document versions and the permission changes that could affect it,
and reruns only the steps whose fingerprints changed. We evaluate it on DeltaBench-EDGAR, a
benchmark we built from public SEC 10-K filings (33 companies, two fiscal years each, 507 test
turns), against eight baselines.

DeltaQuery's output equals a full re-run on every test turn and it performs 41% fewer
searches than a full re-run (0.593x, 95% interval [0.568, 0.620]). We report three results that
limit any broader claim. First, it does **not** beat an exact operator cache on cost (1.119x
[1.100, 1.138]); that cache is cheaper only because it serves revoked or stale text on 23% of
turns. Second, a simple *provenance* rule ("rerun a step only if a revoked document is in its
cached result") matched DeltaQuery's cost and output on every turn, although we show it is not
exact in general. Third, a pre-registered attempt to share ranked results across users with
different permissions was exact but saved only 14–15% over the best exact baseline, below the
25% bar we set in advance. Along the way we found and fixed a ranking side channel in our own
hybrid retriever: BM25 statistics computed over all documents let hidden documents change the
order of visible results.

## 1. Problem

A conversation with a RAG system is a sequence of related questions:

1. "What were Apple's and Microsoft's revenue and net income?"
2. "Replace Microsoft with Alphabet."
3. The company files a new annual report; the user asks again.
4. Access to one section of Apple's filing is revoked; the user asks again.

Turn 2 shares half its retrieval work with turn 1. Turn 3 shares none, because the documents
changed. Turn 4 should rerun only work that could have been affected by the revoked section.
The question is how to reuse work **exactly**: each turn's evidence should be identical to what a
fresh run would return under the current documents and permissions, while doing less work.

We treat a wrong reuse as worse than a recompute. Every reuse decision is checked against a full
re-run on every benchmark turn.

## 2. System

**Plans.** A language model (local qwen3.5:4b) maps each message to a typed *intent* (entities,
metrics, constraints) under a JSON schema; nothing else it says is used. A deterministic planner
expands the intent into a directed acyclic graph of operators: per (company, metric) slot, a BM25
search and a dense search (bge-m3), reciprocal-rank fusion, a deterministic row-label rerank,
and a final merge. Edges come from the plan template, never from model text.

**Signatures.** Each step's signature is a hash over the canonical operator, its version and
parameters, the content hashes of its inputs, the document snapshot, index and model versions,
the access scope, and the set of revoked sources that *could* affect the step (its
`access_dependencies`, see below). The step's position in the plan is not included, so identical
work is recognized across different questions. Because inputs enter by content hash, a step that
reruns but returns the same passages does not invalidate its consumers (*early cutoff*, as in
build systems).

**Validation.** A signature match only proposes reuse. A separate validator rechecks scope,
revocations, versions and freshness, and fails closed. If one signature ever yields two
different contents, the runtime raises an error instead of continuing.

**Permission changes (the domain rule).** A revoked source affects a retrieval step if it lies in
the step's *domain*: the passages that step was allowed to search (same scope, same entity
filter). A revocation of an Apple section reruns Apple's searches and their consumers; a Google
search is untouched.

**Other safeguards.** Each request has an epoch; a result from a superseded request cannot be
committed. Answers are generated as structured facts; a value is kept only if it occurs in the
cited passage's text.

## 3. Benchmark: DeltaBench-EDGAR

- **Corpus.** Public 10-K filings from SEC EDGAR for 33 companies chosen for sector spread before
  looking at the data. Snapshot 0 is each company's second-latest 10-K; snapshot 1 is the latest,
  a real document update. Each 10-K item is one source (712 sources), which can be revoked
  independently. About 86,000 passages per snapshot, mostly table rows.
- **Ground truth without hand labels.** Eight metrics (revenue, net income, total assets, diluted
  EPS, cash, operating income, long-term debt, R&D). The correct passage for a (company, metric)
  slot is the block that carries the filer's own inline-XBRL tag for the company-wide,
  full-period value and agrees with the SEC company-facts API. In a feasibility probe, all 92
  values reported by the API for 13 filings were tagged in the filing text.
- **Sequences.** 200 generated revision sequences (1,007 turns), split by company. The test split
  has 100 sequences and 507 turns. Revision kinds: new question, unrelated question, add entity,
  replace entity, source update (switch to the newer 10-K) and revocation (remove one 10-K
  section that holds a correct passage for the current question).
- **Metrics.** Retrieval operations per turn (BM25 and dense executions), *stale-turn rate*
  (share of turns whose evidence cites a revoked source or an outdated version), *output
  equality* (ordered final evidence identical to a full re-run), and slot recall (share of
  slots whose correct passage is retrieved).

A synthetic benchmark (40 invented providers, 750 test turns) was used during development. It
saturates recall (1.000), so it cannot separate retrieval quality.

## 4. Main comparison

EDGAR test split, cold cache per sequence, same plans for every system, one trial (operation
counts and outputs are deterministic). Intervals are bootstrap 95% intervals over sequences.

| System | Searches per turn | Stale or revoked turns | Output equal to full |
|---|---:|---:|---:|
| Full re-run | 5.321 | 0 | 507 / 507 |
| Cache cleared on any permission change | 3.531 | 0 | 507 / 507 |
| **DeltaQuery (domain rule)** | **3.156** | **0** | **507 / 507** |
| Cache with provenance rule | 3.156 | 0 | 507 / 507 |
| Cache, revoked passages filtered from hits | 2.821 | 0 | 406 / 507 |
| Exact cache with versions, ignores permissions | 2.821 | 23% | 390 / 507 |
| Exact cache, ignores versions and permissions | 2.225 | 46% | 275 / 507 |
| Semantic cache (similarity 0.95) | 2.998 | 33% | 310 / 507 |

**Findings.**

1. *Exactness.* DeltaQuery's output equals a full re-run on all 507 turns.
2. *Against re-running.* 0.593x the searches [0.568, 0.620].
3. *Against exact caching (our go/no-go test, stated in advance): no win.* 1.119x
   [1.100, 1.138]. The version-aware exact cache spends zero searches on revocation turns
   because it serves the revoked text; DeltaQuery reruns 2.36 searches on such turns.
4. *Against coarse permission handling.* Clearing the cache on any permission change costs 12%
   more (DeltaQuery 0.894x [0.878, 0.910]).
5. *Filtering is not enough.* Removing revoked passages from cached hits leaks no text, but a
   top-5 list with one passage removed is not the top 5 a fresh search returns. Output differed
   on 101 turns.

The same pattern holds on the synthetic benchmark (DeltaQuery 0.557x full, 1.091x exact cache,
1.006x provenance rule, 0 stale turns).

## 5. Negative result 1: a simple provenance rule ties

The provenance rule reruns a cached step only if a revoked source appears in that step's own
cached result. Before running it we wrote that if this rule were safe, output-identical and no
more expensive, precise invalidation would not count as a contribution. It was all three: same
cost (1.000x) and equal output on every turn, cold, on both benchmarks.

The rule is not exact in general. With visible-only BM25 statistics (Section 7), revoking
documents *outside* a step's result changes document frequencies and can reorder what remains.
`tests/test_score_leakage.py` contains a counterexample: revoking four long passages that
mention "merger", none in the top result, changes the top result. Our benchmark does not expose
this: each sequence has at most one revocation, always of a section holding the answer, so the
revoked source is almost always in the result anyway.

With one cache shared across sequences, DeltaQuery needed 1.191 searches per turn and the
provenance cache 1.886. We do not count this as a win: our provenance baseline keeps one entry
per key and rejects it when any previously hidden source becomes readable, and permissions reset
between sequences, which real users' do not. A provenance cache with several entries per key
should close most of the gap.

**What this leaves.** The domain rule is exact by construction and costs the same here. That is
a correctness argument, not a measured advantage.

## 6. Negative result 2: sharing ranked results across users

**Idea.** When users with different permissions ask the same question, can they share one search
and each receive exactly what a fresh search under their own permissions returns? Dense scores
depend only on the query and the passage, so for a dense step we stored a *certificate*: the
top K' = 2k passages over the step's whole domain. A user's result is that list with their
hidden sources removed, cut to k. If fewer than k remain and the list did not cover the whole
domain, the step searches again. BM25 steps get no certificate, because with visible-only
statistics their scores differ between users.

**Pre-registered setup.** 20 simulated users in 4 groups. Each source is restricted with
probability r and then visible to one group. Levels r = 0.1 and 0.3 (realistic) and 0.5
(stress), three permission seeds each. EDGAR test split, sequence i asked by user i mod 20, one
cache shared by everyone. Systems: full re-run; one exact cache per user; `same_vis`, one shared
step cache keyed additionally on the user's hidden sources inside the step's domain (the best
exact baseline); and `cert`, `same_vis` plus certificates. Pass rule: `cert` exact on every turn
and at least 25% fewer searches than `same_vis` at both r = 0.1 and r = 0.3.

**Result: fail.** All systems were exact on 507/507 turns in all 9 runs.

| Restricted share r | Full | Per-user caches | `same_vis` | `cert` | `cert` saving |
|---|---:|---:|---:|---:|---:|
| 0.1 | 5.321 | 2.627 | 1.479 | 1.252 | 15.3% |
| 0.3 | 5.321 | 2.627 | 1.801 | 1.556 | 13.6% |
| 0.5 (stress) | 5.321 | 2.627 | 1.870 | 1.732 | 7.4% |

Searches per turn, mean of three seeds. Per-seed savings ranged from 5% to 22%.

**Why.** After a user's hidden sources were removed, the stored top-60 list often had fewer than
the 30 visible passages a step needs, so the step had to search again. This happened on 7–40% of
certificate attempts per run at the realistic levels and up to 47% at r = 0.5. Since half the
searches are BM25 and get no certificate, the saving was capped near 50% even before these
fallbacks. A longer list would help; choosing its length after seeing these results would be
tuning on the test, so we did not.

**Exploratory, not pre-registered.** `same_vis`, which uses only DeltaQuery's existing per-step
keys, needed 44%, 31% and 29% fewer searches than separate per-user caches at r = 0.1, 0.3 and
0.5. We did not compare it with a cache shared by users with *identical* access, the obvious
stronger baseline, so we make no claim about it.

## 7. A ranking side channel in our own retriever

Our BM25 originally computed document frequencies and average length over all passages,
including those in other scopes and revoked sources. No hidden text was ever returned, but the
*order* of visible results depended on the words in hidden documents. In a five-document example,
whether hidden documents mention "merger" or "layoff" decides which of two visible passages ranks
first, so a user can learn which words hidden documents contain. This class of leak is known
(Büttcher and Clarke, USENIX FAST 2005; Espiritu and Cash, USENIX Security 2026). We did not
discover it, we found that our system had it.

**Fix.** Statistics are computed per search over the step's own candidates only (same scope,
not revoked, same entity filter). The operator and index versions changed so that no old artifact
can be reused. Regression tests compare scores and order with and without hidden passages; 12 of
them fail on the old code. Dense scores were tested to be independent of other passages.

**Consequences.** Reuse cost did not change (3.156 searches per turn before and after). Slot recall
went from 0.8219 to 0.8232. The fix makes the provenance rule inexact (Section 5) and blocks
certificate sharing for BM25 (Section 6). Not addressed: timing and cache-hit side channels, and
version hashes in traces that change when hidden documents change.

## 8. Retrieval and answers (context, not reuse results)

These numbers are the same for every correct system; reuse neither helps nor hurts them.

- **Slot recall** on the test split: 0.435 (BM25 + hashing embedder, context prefix on every row)
  → 0.451 (bge-m3) → 0.609 (no context prefix) → 0.822 (30 candidates, then a deterministic
  row-label rerank to 5). The rerank was chosen on the dev split under a pre-registered rule. The
  prefix was dropped after an ablation on the *test* split, so the last two numbers are not fully
  held out. A later dev check agreed with the choice (0.366 vs 0.614).
- **End to end** (qwen3.5:4b, 20 test sequences, 107 turns, 323 slots): the intent compiler matched
  the benchmark intent on 107/107 turns. Exact-figure accuracy rose from 0.372 to 0.635 when we
  fixed a silent 12-passage evidence cap and showed table column headers to the model (paired
  bootstrap difference [0.204, 0.318]; the interval was added after seeing the estimate). After
  the BM25 fix: 0.644, not distinguishable from 0.635. About a quarter of slots still get a wrong
  value. Values are checked to occur in the cited passage, which does not make them correct.
- **Latency.** Retrieval takes under 0.1 s of an 8–10 s turn with a local model, so saved searches
  barely change response time in this setup. They would matter with slow or paid retrieval.

## 9. Threats to validity

- **One benchmark, one domain, built by us.** Financial filings, eight metrics, generated
  revision sequences.
- **Simulated permissions.** Revocations always target a section holding the answer, at most one
  per sequence, with no restorations. The cross-user test uses random group ownership.
- **Single trials** for deterministic quantities; end-to-end results are one run per setting
  with one small model.
- **Benchmark reuse.** Test sequences 1–20 were read for error analysis and became development
  data. Sequences 21–40 were run three times but not read.
- **Coarse document updates.** One new document reruns every search in its snapshot.
- **Related work** was surveyed in a first pass only. Version-checked answer caching on SEC
  filings exists (FinCacheServe, arXiv 2607.26076), as do stage-level and partial reuse
  (SemanticALLI 2601.16286, SemReuse 2610.16035) and permission-aware RAG caches. We found no
  work that combines partial reuse on revised questions with both document and permission
  changes, but we do not claim novelty.

## 10. Conclusion

Exact incremental retrieval for revised questions works: on real filings it saves 41% of
searches with output identical to a fresh run, and it never serves revoked or outdated text. It
did not beat simpler designs where we hoped it would. An exact cache that ignores permissions is
cheaper but unsafe; a provenance rule matched it on our benchmark; and sharing ranked results
across permission sets saved too little to justify itself. The most useful lessons were about
evaluation: compare against permission-aware baselines, not only unsafe ones, check output
against a fresh run on every turn, and look for side channels in scoring, where our own leak
hid behind results that looked stable.

## Reproducing

```
uv run pytest                                              # 184 offline tests
uv run python examples/demo.py                             # deterministic demo, no network
uv run python -m deltaquery.eval oracle --bench edgar ...  # see project.md for each phase's command
uv run python -m deltaquery.eval.sharing                   # Section 6 (needs the EDGAR build and Ollama)
```

The EDGAR world is rebuilt from public SEC data by `deltaquery/eval/edgar_bench.py`; requests
need a contact address in `SEC_USER_AGENT`. Raw logs and reports are in `results/deltabench/`.

*Most of the code was written with an AI coding assistant. The design decisions,
pre-registrations and their outcomes are recorded in `project.md`.*
