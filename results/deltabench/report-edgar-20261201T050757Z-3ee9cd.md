# DeltaBench report: 20261201T050757Z-3ee9cd

Dataset `deltabench-edgar-v1` (real SEC 10-K filings; recall = share of company x metric slots hit), 100 sequences, 507 turns per system per trial, 3 trials, cold start per sequence, planner variant C, splits test. Oracle-intent track: every system receives the gold intent, so differences are about reuse only. Latency is retrieval-side wall time on one machine; it includes each system's own bookkeeping (SQLite store for `deltaquery`/`full`, in-memory dicts for the cache baselines).

## Overall

| system | retrieval ops / turn | executed nodes / turn | p50 ms | p95 ms | evidence recall | stale-turn rate |
|---|---:|---:|---:|---:|---:|---:|
| full | 5.32 | 11.16 | 171.0 | 411.2 | 0.435 | 0.000 |
| abl_no_deps | 3.16 | 3.55 | 113.7 | 259.8 | 0.078 | 0.438 |
| conv_hybrid | 2.00 | 3.00 | 2624.3 | 3825.5 | 0.034 | 0.000 |
| exact_naive | 2.22 | 5.07 | 99.3 | 319.2 | 0.335 | 0.464 |
| abl_no_versions | 2.56 | 5.86 | 91.9 | 227.8 | 0.335 | 0.270 |
| dq_coarse_policy | 3.53 | 7.86 | 123.5 | 299.1 | 0.435 | 0.000 |
| dq_no_memcache | 3.16 | 7.14 | 133.0 | 374.0 | 0.435 | 0.000 |
| semantic@0.95 | 3.55 | 7.38 | 145.1 | 506.0 | 0.360 | 0.310 |
| dq_no_sufficiency | 3.16 | 7.14 | 126.0 | 344.0 | 0.435 | 0.000 |
| deltaquery | 3.16 | 7.14 | 132.7 | 371.0 | 0.435 | 0.000 |
| abl_dq_keys | 3.16 | 7.14 | 127.3 | 342.8 | 0.435 | 0.000 |
| exact_versioned | 2.82 | 6.36 | 120.8 | 337.3 | 0.435 | 0.241 |

## Ratios with 95% bootstrap CIs (over sequences)

| comparison | retrieval ops ratio | latency ratio |
|---|---|---|
| deltaquery / full | 0.593 [0.568, 0.620] | 0.816 [0.780, 0.856] |
| deltaquery / exact_versioned | 1.119 [1.100, 1.138] | 1.155 [1.128, 1.185] |
| deltaquery / exact_naive | 1.418 [1.358, 1.479] | 1.453 [1.392, 1.522] |
| abl_dq_keys / exact_versioned | 1.119 [1.100, 1.138] | 1.090 [1.061, 1.121] |
| deltaquery / abl_dq_keys | 1.000 [1.000, 1.000] | 1.060 [1.033, 1.088] |
| deltaquery / dq_coarse_policy | 0.894 [0.878, 0.910] | 1.188 [1.154, 1.226] |
| deltaquery / dq_no_memcache | 1.000 [1.000, 1.000] | 1.020 [0.991, 1.049] |
| deltaquery / dq_no_sufficiency | 1.000 [1.000, 1.000] | 1.160 [1.131, 1.190] |

## Stale-turn rate and recall by revision kind

Stale-turn rate (fraction of turns whose output cites an outdated or revoked source):

| kind | n | full | abl_no_deps | conv_hybrid | exact_naive | abl_no_versions | dq_coarse_policy | dq_no_memcache | semantic@0.95 | dq_no_sufficiency | deltaquery | abl_dq_keys | exact_versioned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| new | 100 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| add_dimension | 55 | 0.000 | 0.382 | 0.000 | 0.418 | 0.200 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.273 |
| replace_entity | 64 | 0.000 | 0.484 | 0.000 | 0.469 | 0.297 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.203 |
| revoke_source | 72 | 0.000 | 0.514 | 0.000 | 1.000 | 0.208 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| source_update | 63 | 0.000 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| repeat | 40 | 0.000 | 0.525 | 0.000 | 0.600 | 0.350 | 0.000 | 0.000 | 0.525 | 0.000 | 0.000 | 0.000 | 0.300 |
| add_entity | 45 | 0.000 | 0.400 | 0.000 | 0.489 | 0.311 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.222 |
| unrelated | 60 | 0.000 | 0.467 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| remove_dimension | 6 | 0.000 | 0.500 | 0.000 | 0.167 | 0.167 | 0.000 | 0.000 | 0.167 | 0.000 | 0.000 | 0.000 | 0.000 |
| remove_entity | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

Retrieval ops per turn:

| kind | full | abl_no_deps | conv_hybrid | exact_naive | abl_no_versions | dq_coarse_policy | dq_no_memcache | semantic@0.95 | dq_no_sufficiency | deltaquery | abl_dq_keys | exact_versioned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| new | 4.00 | 4.00 | 2.00 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 |
| add_dimension | 9.38 | 4.33 | 2.00 | 4.33 | 4.33 | 4.33 | 4.33 | 9.38 | 4.33 | 4.33 | 4.33 | 4.33 |
| replace_entity | 5.28 | 2.38 | 2.00 | 2.38 | 2.38 | 2.38 | 2.38 | 5.28 | 2.38 | 2.38 | 2.38 | 2.38 |
| revoke_source | 5.00 | 2.36 | 2.00 | 0.00 | 2.36 | 5.00 | 2.36 | 0.00 | 2.36 | 2.36 | 2.36 | 0.00 |
| source_update | 4.76 | 4.76 | 2.00 | 0.00 | 0.00 | 4.76 | 4.76 | 0.00 | 4.76 | 4.76 | 4.76 | 4.76 |
| repeat | 4.85 | 0.00 | 2.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| add_entity | 6.98 | 2.22 | 2.00 | 2.18 | 2.18 | 2.22 | 2.22 | 6.40 | 2.22 | 2.22 | 2.22 | 2.22 |
| unrelated | 4.00 | 4.00 | 2.00 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 |
| remove_dimension | 4.67 | 0.00 | 2.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.33 | 0.00 | 0.00 | 0.00 | 0.00 |
| remove_entity | 4.00 | 0.00 | 2.00 | 0.00 | 0.00 | 0.00 | 0.00 | 4.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Evidence recall:

| kind | full | abl_no_deps | conv_hybrid | exact_naive | abl_no_versions | dq_coarse_policy | dq_no_memcache | semantic@0.95 | dq_no_sufficiency | deltaquery | abl_dq_keys | exact_versioned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| new | 0.405 | 0.215 | 0.025 | 0.405 | 0.405 | 0.405 | 0.405 | 0.405 | 0.405 | 0.405 | 0.405 | 0.405 |
| add_dimension | 0.430 | 0.060 | 0.028 | 0.383 | 0.383 | 0.430 | 0.430 | 0.430 | 0.430 | 0.430 | 0.430 | 0.430 |
| replace_entity | 0.426 | 0.016 | 0.043 | 0.365 | 0.365 | 0.426 | 0.426 | 0.426 | 0.426 | 0.426 | 0.426 | 0.426 |
| revoke_source | 0.390 | 0.097 | 0.032 | 0.333 | 0.333 | 0.390 | 0.390 | 0.362 | 0.390 | 0.390 | 0.390 | 0.390 |
| source_update | 0.481 | 0.000 | 0.022 | 0.000 | 0.000 | 0.481 | 0.481 | 0.000 | 0.481 | 0.481 | 0.481 | 0.481 |
| repeat | 0.419 | 0.069 | 0.025 | 0.294 | 0.294 | 0.419 | 0.419 | 0.306 | 0.419 | 0.419 | 0.419 | 0.419 |
| add_entity | 0.450 | 0.067 | 0.072 | 0.374 | 0.374 | 0.450 | 0.450 | 0.450 | 0.450 | 0.450 | 0.450 | 0.450 |
| unrelated | 0.467 | 0.000 | 0.025 | 0.467 | 0.467 | 0.467 | 0.467 | 0.467 | 0.467 | 0.467 | 0.467 | 0.467 |
| remove_dimension | 0.750 | 0.083 | 0.083 | 0.583 | 0.583 | 0.750 | 0.750 | 0.583 | 0.750 | 0.750 | 0.750 | 0.750 |
| remove_entity | 0.500 | 0.250 | 0.250 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |

## Split

| system | dev recall | test recall | dev stale | test stale |
|---|---:|---:|---:|---:|
| full | n/a | 0.435 | n/a | 0.000 |
| abl_no_deps | n/a | 0.078 | n/a | 0.438 |
| conv_hybrid | n/a | 0.034 | n/a | 0.000 |
| exact_naive | n/a | 0.335 | n/a | 0.464 |
| abl_no_versions | n/a | 0.335 | n/a | 0.270 |
| dq_coarse_policy | n/a | 0.435 | n/a | 0.000 |
| dq_no_memcache | n/a | 0.435 | n/a | 0.000 |
| semantic@0.95 | n/a | 0.360 | n/a | 0.310 |
| dq_no_sufficiency | n/a | 0.435 | n/a | 0.000 |
| deltaquery | n/a | 0.435 | n/a | 0.000 |
| abl_dq_keys | n/a | 0.435 | n/a | 0.000 |
| exact_versioned | n/a | 0.435 | n/a | 0.241 |

## Go / no-go reading (RESEARCH_LOG.md, experiment 1)

- Cost: DeltaQuery uses more retrieval ops than `exact_versioned` (ratio 1.119, 95% CI [1.100, 1.138]).
- Correctness: stale turns per sequence, DeltaQuery 0.000 [0.000, 0.000] vs `exact_versioned` 1.220 [1.010, 1.430].
- Per §18, a paper claim needs a *cost* win over exact operator caching at preserved quality. Any advantage shown here that comes only from stale-reuse avoidance is a correctness/safety result, not a cost result. Real filings, but one benchmark built here; absolute recall is bounded by the retrievers, equally for every system.
