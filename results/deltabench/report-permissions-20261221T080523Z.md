# DeltaBench-EDGAR: realistic permission workload (run 20261221T080523Z)

Test split (100 sequences, 507 turns) as one stream from 20 users in 6 groups, one shared cache per system, never emptied.
Before each turn, with probability 0.2, one access event: a user joins or leaves a group, or a section is restricted or opened.
All documents switch to the newer filing halfway through the stream. r = share of sections restricted at the start; 3 seeds per level.

Columns: searches per turn; turns citing a section hidden from that user or outdated (unsafe); turns whose output differs from full re-execution; mean recall.

## r = 0.1, seed 0

Mean hidden sections per turn: 45; turns preceded by an access event: 91.

| System | Searches/turn | Unsafe turns | Differ from full | Recall |
|---|---:|---:|---:|---:|
| Full re-execution (reference) | 5.321 | 0 | 0 | 0.8057 |
| DejaRAG (exact reuse) | 1.487 | 0 | 0 | 0.8057 |
| DejaRAG + dense basis reuse | 1.396 | 0 | 0 | 0.8057 |
| Exact cache keyed by visible set | 2.473 | 0 | 0 | 0.8057 |
| Provenance rule | 2.294 | 0 | 1 | 0.8057 |
| Post-filter | 0.801 | 0 | 76 | 0.7737 |
| SSC-style cache (0.95) | 2.935 | 0 | 27 | 0.7939 |
| Version-aware cache, ignores permissions | 0.801 | 28 | 79 | 0.7737 |

Search ratios (95% bootstrap interval over sequences):

- dejarag / exact_scope: 0.601 [0.557, 0.649]
- dejarag / exact_provenance: 0.648 [0.602, 0.697]
- dejarag / full: 0.279 [0.254, 0.306]
- dq_dense_basis / dejarag: 0.939 [0.919, 0.958]

## r = 0.1, seed 1

Mean hidden sections per turn: 41; turns preceded by an access event: 102.

| System | Searches/turn | Unsafe turns | Differ from full | Recall |
|---|---:|---:|---:|---:|
| Full re-execution (reference) | 5.321 | 0 | 0 | 0.8023 |
| DejaRAG (exact reuse) | 1.609 | 0 | 0 | 0.8023 |
| DejaRAG + dense basis reuse | 1.497 | 0 | 0 | 0.8023 |
| Exact cache keyed by visible set | 2.359 | 0 | 0 | 0.8023 |
| Provenance rule | 2.199 | 0 | 0 | 0.8023 |
| Post-filter | 0.801 | 0 | 57 | 0.7798 |
| SSC-style cache (0.95) | 2.953 | 0 | 25 | 0.7990 |
| Version-aware cache, ignores permissions | 0.801 | 21 | 74 | 0.7798 |

Search ratios (95% bootstrap interval over sequences):

- dejarag / exact_scope: 0.682 [0.634, 0.729]
- dejarag / exact_provenance: 0.732 [0.685, 0.776]
- dejarag / full: 0.302 [0.278, 0.328]
- dq_dense_basis / dejarag: 0.930 [0.909, 0.948]

## r = 0.1, seed 2

Mean hidden sections per turn: 54; turns preceded by an access event: 94.

| System | Searches/turn | Unsafe turns | Differ from full | Recall |
|---|---:|---:|---:|---:|
| Full re-execution (reference) | 5.321 | 0 | 0 | 0.8131 |
| DejaRAG (exact reuse) | 1.550 | 0 | 0 | 0.8131 |
| DejaRAG + dense basis reuse | 1.410 | 0 | 0 | 0.8131 |
| Exact cache keyed by visible set | 2.414 | 0 | 0 | 0.8131 |
| Provenance rule | 2.256 | 0 | 0 | 0.8131 |
| Post-filter | 0.801 | 0 | 86 | 0.7849 |
| SSC-style cache (0.95) | 2.955 | 0 | 22 | 0.8040 |
| Version-aware cache, ignores permissions | 0.801 | 51 | 100 | 0.7658 |

Search ratios (95% bootstrap interval over sequences):

- dejarag / exact_scope: 0.642 [0.602, 0.685]
- dejarag / exact_provenance: 0.687 [0.642, 0.735]
- dejarag / full: 0.291 [0.267, 0.318]
- dq_dense_basis / dejarag: 0.910 [0.884, 0.935]

## r = 0.3, seed 0

Mean hidden sections per turn: 132; turns preceded by an access event: 103.

| System | Searches/turn | Unsafe turns | Differ from full | Recall |
|---|---:|---:|---:|---:|
| Full re-execution (reference) | 5.321 | 0 | 0 | 0.7981 |
| DejaRAG (exact reuse) | 1.964 | 0 | 0 | 0.7981 |
| DejaRAG + dense basis reuse | 1.813 | 0 | 0 | 0.7981 |
| Exact cache keyed by visible set | 2.418 | 0 | 0 | 0.7981 |
| Provenance rule | 2.241 | 0 | 0 | 0.7981 |
| Post-filter | 0.801 | 0 | 123 | 0.7389 |
| SSC-style cache (0.95) | 3.067 | 0 | 49 | 0.7838 |
| Version-aware cache, ignores permissions | 0.801 | 47 | 131 | 0.7389 |

Search ratios (95% bootstrap interval over sequences):

- dejarag / exact_scope: 0.812 [0.777, 0.845]
- dejarag / exact_provenance: 0.877 [0.840, 0.913]
- dejarag / full: 0.369 [0.343, 0.395]
- dq_dense_basis / dejarag: 0.923 [0.901, 0.942]

## r = 0.3, seed 1

Mean hidden sections per turn: 138; turns preceded by an access event: 102.

| System | Searches/turn | Unsafe turns | Differ from full | Recall |
|---|---:|---:|---:|---:|
| Full re-execution (reference) | 5.321 | 0 | 0 | 0.8041 |
| DejaRAG (exact reuse) | 2.020 | 0 | 0 | 0.8041 |
| DejaRAG + dense basis reuse | 1.880 | 0 | 0 | 0.8041 |
| Exact cache keyed by visible set | 2.383 | 0 | 0 | 0.8041 |
| Provenance rule | 2.252 | 0 | 0 | 0.8041 |
| Post-filter | 0.801 | 0 | 125 | 0.7586 |
| SSC-style cache (0.95) | 3.026 | 0 | 53 | 0.8053 |
| Version-aware cache, ignores permissions | 0.801 | 75 | 154 | 0.7547 |

Search ratios (95% bootstrap interval over sequences):

- dejarag / exact_scope: 0.848 [0.813, 0.883]
- dejarag / exact_provenance: 0.897 [0.858, 0.935]
- dejarag / full: 0.380 [0.354, 0.405]
- dq_dense_basis / dejarag: 0.931 [0.910, 0.949]

## r = 0.3, seed 2

Mean hidden sections per turn: 162; turns preceded by an access event: 113.

| System | Searches/turn | Unsafe turns | Differ from full | Recall |
|---|---:|---:|---:|---:|
| Full re-execution (reference) | 5.321 | 0 | 0 | 0.8787 |
| DejaRAG (exact reuse) | 2.008 | 0 | 0 | 0.8787 |
| DejaRAG + dense basis reuse | 1.911 | 0 | 0 | 0.8787 |
| Exact cache keyed by visible set | 2.462 | 0 | 0 | 0.8787 |
| Provenance rule | 2.288 | 0 | 1 | 0.8787 |
| Post-filter | 0.801 | 0 | 188 | 0.8294 |
| SSC-style cache (0.95) | 3.312 | 0 | 65 | 0.8762 |
| Version-aware cache, ignores permissions | 0.801 | 82 | 200 | 0.8294 |

Search ratios (95% bootstrap interval over sequences):

- dejarag / exact_scope: 0.816 [0.776, 0.853]
- dejarag / exact_provenance: 0.878 [0.838, 0.913]
- dejarag / full: 0.377 [0.352, 0.402]
- dq_dense_basis / dejarag: 0.952 [0.937, 0.965]

## Reading

- DejaRAG (with and without dense basis reuse) matched full re-execution on every turn of all 6 runs and never cited a hidden or outdated section.
- The version-aware cache that ignores permissions served a hidden or outdated section on 21-82 turns per run (4-16%).
- Among caches that never serve hidden text: the visible-set cache is exact by construction; the provenance rule differed from a fresh search on 2 turns in total (recall unchanged); the SSC-style cache on 22-65 turns per run; the post-filter on 57-188.
- DejaRAG used fewer searches than the visible-set cache (0.60-0.85x) and the provenance rule (0.65-0.90x) in every run, with the whole interval below 1.0. Dense basis reuse saved a further 5-9%.
- Caveat: turns in one stream are not independent, so intervals over sequences understate uncertainty; the seeds are the replicates. The provenance baseline keeps one entry per key, so it recomputes when users with different visibility alternate.
