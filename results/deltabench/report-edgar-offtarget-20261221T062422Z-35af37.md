# DeltaBench report: 20261221T062422Z-35af37

Dataset `deltabench-edgar-v1` (real SEC 10-K filings; recall = share of company x metric slots hit), 100 sequences, 507 turns per system per trial, 1 trials, cold start per sequence, planner variant R3, splits test. Oracle-intent track: every system receives the gold intent, so differences are about reuse only. Latency is retrieval-side wall time on one machine; it includes each system's own bookkeeping (SQLite store for `dejarag`/`full`, in-memory dicts for the cache baselines).

## Overall

| system | retrieval ops / turn | executed nodes / turn | p50 ms | p95 ms | evidence recall | stale-turn rate |
|---|---:|---:|---:|---:|---:|---:|
| exact_versioned | 2.82 | 7.77 | 28.3 | 56.8 | 0.806 | 0.002 |
| full | 5.32 | 13.82 | 48.9 | 109.6 | 0.806 | 0.000 |
| exact_scope | 3.53 | 9.63 | 33.8 | 68.6 | 0.806 | 0.000 |
| dq_dense_basis | 2.99 | 8.56 | 40.2 | 71.4 | 0.806 | 0.000 |
| dejarag | 3.16 | 8.72 | 40.7 | 72.0 | 0.806 | 0.000 |
| full_dense_basis | 5.32 | 13.82 | 47.1 | 107.9 | 0.806 | 0.000 |
| exact_provenance | 2.84 | 7.82 | 27.9 | 55.9 | 0.806 | 0.000 |
| exact_postfilter | 2.82 | 7.80 | 27.7 | 55.0 | 0.806 | 0.000 |

## Ratios with 95% bootstrap CIs (over sequences)

| comparison | retrieval ops ratio | latency ratio |
|---|---|---|
| dejarag / full | 0.593 [0.568, 0.620] | 0.650 [0.592, 0.718] |
| dejarag / exact_versioned | 1.119 [1.100, 1.138] | 1.300 [1.163, 1.450] |

## Stale-turn rate and recall by revision kind

Stale-turn rate (fraction of turns whose output cites an outdated or revoked source):

| kind | n | exact_versioned | full | exact_scope | dq_dense_basis | dejarag | full_dense_basis | exact_provenance | exact_postfilter |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| new | 100 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| add_dimension | 55 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| replace_entity | 64 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| revoke_source | 72 | 0.014 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| source_update | 63 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| repeat | 40 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| add_entity | 45 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| unrelated | 60 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| remove_dimension | 6 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| remove_entity | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

Retrieval ops per turn:

| kind | exact_versioned | full | exact_scope | dq_dense_basis | dejarag | full_dense_basis | exact_provenance | exact_postfilter |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| new | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 |
| add_dimension | 4.33 | 9.38 | 4.33 | 4.33 | 4.33 | 9.38 | 4.33 | 4.33 |
| replace_entity | 2.38 | 5.28 | 2.38 | 2.38 | 2.38 | 5.28 | 2.38 | 2.38 |
| revoke_source | 0.00 | 5.00 | 5.00 | 1.22 | 2.36 | 5.00 | 0.11 | 0.00 |
| source_update | 4.76 | 4.76 | 4.76 | 4.76 | 4.76 | 4.76 | 4.76 | 4.76 |
| repeat | 0.00 | 4.85 | 0.00 | 0.00 | 0.00 | 4.85 | 0.00 | 0.00 |
| add_entity | 2.22 | 6.98 | 2.22 | 2.22 | 2.22 | 6.98 | 2.22 | 2.22 |
| unrelated | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 |
| remove_dimension | 0.00 | 4.67 | 0.00 | 0.00 | 0.00 | 4.67 | 0.00 | 0.00 |
| remove_entity | 0.00 | 4.00 | 0.00 | 0.00 | 0.00 | 4.00 | 0.00 | 0.00 |

Evidence recall:

| kind | exact_versioned | full | exact_scope | dq_dense_basis | dejarag | full_dense_basis | exact_provenance | exact_postfilter |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| new | 0.790 | 0.790 | 0.790 | 0.790 | 0.790 | 0.790 | 0.790 | 0.790 |
| add_dimension | 0.817 | 0.817 | 0.817 | 0.817 | 0.817 | 0.817 | 0.817 | 0.817 |
| replace_entity | 0.799 | 0.799 | 0.799 | 0.799 | 0.799 | 0.799 | 0.799 | 0.799 |
| revoke_source | 0.797 | 0.797 | 0.797 | 0.797 | 0.797 | 0.797 | 0.797 | 0.797 |
| source_update | 0.820 | 0.820 | 0.820 | 0.820 | 0.820 | 0.820 | 0.820 | 0.820 |
| repeat | 0.773 | 0.773 | 0.773 | 0.773 | 0.773 | 0.773 | 0.773 | 0.773 |
| add_entity | 0.846 | 0.846 | 0.846 | 0.846 | 0.846 | 0.846 | 0.846 | 0.846 |
| unrelated | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 |
| remove_dimension | 0.958 | 0.958 | 0.958 | 0.958 | 0.958 | 0.958 | 0.958 | 0.958 |
| remove_entity | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 |

## Split

| system | dev recall | test recall | dev stale | test stale |
|---|---:|---:|---:|---:|
| exact_versioned | n/a | 0.806 | n/a | 0.002 |
| full | n/a | 0.806 | n/a | 0.000 |
| exact_scope | n/a | 0.806 | n/a | 0.000 |
| dq_dense_basis | n/a | 0.806 | n/a | 0.000 |
| dejarag | n/a | 0.806 | n/a | 0.000 |
| full_dense_basis | n/a | 0.806 | n/a | 0.000 |
| exact_provenance | n/a | 0.806 | n/a | 0.000 |
| exact_postfilter | n/a | 0.806 | n/a | 0.000 |

## Go / no-go reading (RESEARCH_LOG.md, experiment 1)

- Cost: DejaRAG uses more retrieval ops than `exact_versioned` (ratio 1.119, 95% CI [1.100, 1.138]).
- Correctness: stale turns per sequence, DejaRAG 0.000 [0.000, 0.000] vs `exact_versioned` 0.010 [0.000, 0.030].
- Per §18, a paper claim needs a *cost* win over exact operator caching at preserved quality. Any advantage shown here that comes only from stale-reuse avoidance is a correctness/safety result, not a cost result. Real filings, but one benchmark built here; absolute recall is bounded by the retrievers, equally for every system.
