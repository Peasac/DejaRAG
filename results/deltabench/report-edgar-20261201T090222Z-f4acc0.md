# DeltaBench report: 20261201T090222Z-f4acc0

Dataset `deltabench-edgar-v1` (real SEC 10-K filings; recall = share of company x metric slots hit), 100 sequences, 507 turns per system per trial, 1 trials, cold start per sequence, planner variant R3, splits test. Oracle-intent track: every system receives the gold intent, so differences are about reuse only. Latency is retrieval-side wall time on one machine; it includes each system's own bookkeeping (SQLite store for `deltaquery`/`full`, in-memory dicts for the cache baselines).

## Overall

| system | retrieval ops / turn | executed nodes / turn | p50 ms | p95 ms | evidence recall | stale-turn rate |
|---|---:|---:|---:|---:|---:|---:|
| deltaquery | 3.16 | 8.72 | 62.5 | 111.7 | 0.822 | 0.000 |
| exact_versioned | 2.82 | 7.77 | 46.8 | 88.9 | 0.822 | 0.231 |
| full | 5.32 | 13.82 | 73.7 | 172.2 | 0.822 | 0.000 |

## Ratios with 95% bootstrap CIs (over sequences)

| comparison | retrieval ops ratio | latency ratio |
|---|---|---|
| deltaquery / full | 0.593 [0.568, 0.620] | 0.660 [0.615, 0.711] |
| deltaquery / exact_versioned | 1.119 [1.100, 1.138] | 1.223 [1.125, 1.324] |

## Stale-turn rate and recall by revision kind

Stale-turn rate (fraction of turns whose output cites an outdated or revoked source):

| kind | n | deltaquery | exact_versioned | full |
|---|---:|---:|---:|---:|
| new | 100 | 0.000 | 0.000 | 0.000 |
| add_dimension | 55 | 0.000 | 0.273 | 0.000 |
| replace_entity | 64 | 0.000 | 0.172 | 0.000 |
| revoke_source | 72 | 0.000 | 0.972 | 0.000 |
| source_update | 63 | 0.000 | 0.000 | 0.000 |
| repeat | 40 | 0.000 | 0.275 | 0.000 |
| add_entity | 45 | 0.000 | 0.222 | 0.000 |
| unrelated | 60 | 0.000 | 0.000 | 0.000 |
| remove_dimension | 6 | 0.000 | 0.000 | 0.000 |
| remove_entity | 2 | 0.000 | 0.000 | 0.000 |

Retrieval ops per turn:

| kind | deltaquery | exact_versioned | full |
|---|---:|---:|---:|
| new | 4.00 | 4.00 | 4.00 |
| add_dimension | 4.33 | 4.33 | 9.38 |
| replace_entity | 2.38 | 2.38 | 5.28 |
| revoke_source | 2.36 | 0.00 | 5.00 |
| source_update | 4.76 | 4.76 | 4.76 |
| repeat | 0.00 | 0.00 | 4.85 |
| add_entity | 2.22 | 2.22 | 6.98 |
| unrelated | 4.00 | 4.00 | 4.00 |
| remove_dimension | 0.00 | 0.00 | 4.67 |
| remove_entity | 0.00 | 0.00 | 4.00 |

Evidence recall:

| kind | deltaquery | exact_versioned | full |
|---|---:|---:|---:|
| new | 0.790 | 0.790 | 0.790 |
| add_dimension | 0.819 | 0.819 | 0.819 |
| replace_entity | 0.841 | 0.841 | 0.841 |
| revoke_source | 0.830 | 0.830 | 0.830 |
| source_update | 0.856 | 0.856 | 0.856 |
| repeat | 0.792 | 0.792 | 0.792 |
| add_entity | 0.850 | 0.850 | 0.850 |
| unrelated | 0.800 | 0.800 | 0.800 |
| remove_dimension | 0.958 | 0.958 | 0.958 |
| remove_entity | 0.750 | 0.750 | 0.750 |

## Split

| system | dev recall | test recall | dev stale | test stale |
|---|---:|---:|---:|---:|
| deltaquery | n/a | 0.822 | n/a | 0.000 |
| exact_versioned | n/a | 0.822 | n/a | 0.231 |
| full | n/a | 0.822 | n/a | 0.000 |

## Go / no-go reading (RESEARCH_LOG.md, experiment 1)

- Cost: DeltaQuery uses more retrieval ops than `exact_versioned` (ratio 1.119, 95% CI [1.100, 1.138]).
- Correctness: stale turns per sequence, DeltaQuery 0.000 [0.000, 0.000] vs `exact_versioned` 1.170 [0.960, 1.380].
- Per §18, a paper claim needs a *cost* win over exact operator caching at preserved quality. Any advantage shown here that comes only from stale-reuse avoidance is a correctness/safety result, not a cost result. Real filings, but one benchmark built here; absolute recall is bounded by the retrievers, equally for every system.
