# DeltaBench report: 20261201T091251Z-3cebcc

Dataset `deltabench-edgar-v1` (real SEC 10-K filings; recall = share of company x metric slots hit), 100 sequences, 507 turns per system per trial, 1 trials, cold start per sequence, planner variant R2, splits test. Oracle-intent track: every system receives the gold intent, so differences are about reuse only. Latency is retrieval-side wall time on one machine; it includes each system's own bookkeeping (SQLite store for `deltaquery`/`full`, in-memory dicts for the cache baselines).

## Overall

| system | retrieval ops / turn | executed nodes / turn | p50 ms | p95 ms | evidence recall | stale-turn rate |
|---|---:|---:|---:|---:|---:|---:|
| deltaquery | 3.16 | 7.14 | 59.9 | 113.4 | 0.832 | 0.000 |

## Ratios with 95% bootstrap CIs (over sequences)

| comparison | retrieval ops ratio | latency ratio |
|---|---|---|

## Stale-turn rate and recall by revision kind

Stale-turn rate (fraction of turns whose output cites an outdated or revoked source):

| kind | n | deltaquery |
|---|---:|---:|
| new | 100 | 0.000 |
| add_dimension | 55 | 0.000 |
| replace_entity | 64 | 0.000 |
| revoke_source | 72 | 0.000 |
| source_update | 63 | 0.000 |
| repeat | 40 | 0.000 |
| add_entity | 45 | 0.000 |
| unrelated | 60 | 0.000 |
| remove_dimension | 6 | 0.000 |
| remove_entity | 2 | 0.000 |

Retrieval ops per turn:

| kind | deltaquery |
|---|---:|
| new | 4.00 |
| add_dimension | 4.33 |
| replace_entity | 2.38 |
| revoke_source | 2.36 |
| source_update | 4.76 |
| repeat | 0.00 |
| add_entity | 2.22 |
| unrelated | 4.00 |
| remove_dimension | 0.00 |
| remove_entity | 0.00 |

Evidence recall:

| kind | deltaquery |
|---|---:|
| new | 0.800 |
| add_dimension | 0.820 |
| replace_entity | 0.826 |
| revoke_source | 0.837 |
| source_update | 0.866 |
| repeat | 0.904 |
| add_entity | 0.811 |
| unrelated | 0.817 |
| remove_dimension | 0.958 |
| remove_entity | 0.750 |

## Split

| system | dev recall | test recall | dev stale | test stale |
|---|---:|---:|---:|---:|
| deltaquery | n/a | 0.832 | n/a | 0.000 |
