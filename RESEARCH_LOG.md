# Research log

The experiments behind the README's numbers. For each one, the question and the pass rule were
written down and committed **before** the run; results are reported whether they pass or not.
All runs are on the DeltaBench-EDGAR test split (100 revision sequences, 507 turns) unless noted,
with one trial (search counts, recall and outputs are deterministic). Reports are in
[`results/deltabench/`](results/deltabench/).

## The benchmark: DeltaBench-EDGAR

- 33 companies, two consecutive 10-K filings each (the newer one is a real update). One source
  document per 10-K Item, each revocable on its own.
- Gold passages are the blocks carrying the filer's own inline-XBRL tag for a metric's
  company-wide, full-period value. Recall = share of company x metric slots whose gold passage is
  retrieved.
- 200 sequences (1,007 turns), split by company into dev and test
  ([`bench/deltabench-edgar-v1/`](bench/deltabench-edgar-v1/)). Each sequence has at most one
  revocation (a section that holds an answer for the current question) and at most one switch to
  the newer filings.
- Oracle-intent track: every system gets the correct retrieval plan, so differences come from
  reuse only. `output_key` compares each turn's passages and their order with a full search.

## 1. Does exact reuse beat exact caching on cost? No.

- **Rule fixed in advance:** DejaRAG must use fewer searches than a version-aware exact cache at
  equal recall.
- **Result:** 1.119x the searches [1.100, 1.138]. **Failed.** The cheaper cache saves its 11% by
  serving withdrawn text on 23% of turns.
- Against searching everything again: 0.593x [0.568, 0.620], 0 stale turns, output equal to a full
  search on 507/507 turns.
- Report: [report-edgar-20261203T192322Z-77e256](results/deltabench/report-edgar-20261203T192322Z-77e256.md).

## 2. Retrieval quality (recall), chosen on dev

| Step | Test recall |
|---|---:|
| Context prefix on every row, BM25 + hashing | 0.435 |
| bge-m3 embedder | 0.451 |
| No context prefix | 0.609 |
| Deeper pool + row-label rerank (selected on dev by a fixed rule) | **0.822** |

The rerank was chosen on dev companies under a pre-registered rule. Dropping the prefix was
decided after seeing test results, so the last two rows are not fully held out.

## 3. Permission-aware caches (simple rules)

- **Question:** is DejaRAG's mechanism needed, or does a simple rule on a normal cache do as well?
- Three baselines: clear the cache on any permission change; drop withdrawn passages from hits;
  rerun a step only if a withdrawn source is in its cached result ("provenance rule").
- **Result:** all three had 0 stale turns. The provenance rule cost exactly as much as DejaRAG and
  matched a full search on 507/507 turns. Dropping passages matched on only 406/507.
- **Consequence stated in advance and applied:** precise invalidation, as measured here, is not a
  contribution.

## 4. A ranking leak in permission-aware BM25 (found and fixed)

- BM25 statistics covered all documents, so the order of results a user could see depended on
  words in documents they could not see. No hidden text was returned. Known in search security
  (Buettcher & Clarke, USENIX FAST 2005).
- Fix: statistics over only the passages a step may return.
  [`tests/test_score_leakage.py`](tests/test_score_leakage.py) fails on the old code.
- **Prediction after the fix:** the provenance rule would stop matching a full search after some
  revocations. **Wrong on this benchmark** (still 507/507), because every revocation removed an
  answer-bearing section. See experiment 7.

## 5. Sharing results across users with different permissions: failed

- **Rule fixed in advance:** at least 25% fewer searches than the best exact baseline at two
  realistic overlap levels, with every result equal to a fresh search.
- **Result:** exact on every turn, but 15.3% and 13.6% savings (7.4% under stress). **Failed;**
  idea dropped. Report: `results/deltabench/sharing.jsonl`.

## 6. Dense reuse across revocations, original benchmark: no saving

- **Change:** a dense step's result is reused across revocations of sources it does not contain.
- **Rule:** claim a saving only if the interval's upper bound is below 1.0.
- **Result:** 0 stale turns, 507/507 equal to a full search, and search counts identical to
  DejaRAG on every turn (1.000). **No saving:** each revoked section held the answer, so the
  affected step reran anyway.
- Report: [report-edgar-20261220T202825Z-3e67fe](results/deltabench/report-edgar-20261220T202825Z-3e67fe.md).

## 7. Revocations of sections that hold no answer

- **Variant:** the same 507 turns, but each revocation withdraws a random section of the same
  company that holds no answer
  ([`sequences-offtarget.jsonl`](bench/deltabench-edgar-v1/sequences-offtarget.jsonl), seed 31).
- **Rules:** (1) DejaRAG must match a full search on every turn; (2) claim that the provenance rule
  is not exact only if at least one turn differs, each checked by hand; (3) claim a dense saving
  only if the interval's upper bound is below 1.0.
- **Results:**
  1. DejaRAG and DejaRAG with dense reuse: 0 stale turns, 507/507 equal to a full search.
  2. The provenance rule differed on **4/507 turns** (2 sequences). By hand: one different
     passage, one reordering, both because withdrawing an unrelated section changed that
     company's BM25 statistics. Recall unchanged.
  3. Dense reuse saved **5.1%** of searches: 0.949x [0.941, 0.956].
- **Price of exactness:** the provenance rule is 10% cheaper than DejaRAG here (0.899x
  [0.884, 0.914]); 5.6% with dense reuse (1.056x [1.046, 1.065]).
- Report: [report-edgar-offtarget-20261221T062422Z-35af37](results/deltabench/report-edgar-offtarget-20261221T062422Z-35af37.md).

## End to end (secondary)

Local qwen3.5:4b, 20 test sequences, 107 turns, 323 slots: exact reported figure 0.644, any value
stated 0.892 (difference from the previous setup not significant: [-0.040, 0.062]). These
sequences have been run three times during development and are not fully held out.

## Library features without a benchmark claim

Update patching (`apply_update`) and reuse across revocations for exact vector search are checked
against fresh searches on randomized sequences in the test suite. Their synthetic savings are not
claims; experiment 7 is the only real-data measurement.
