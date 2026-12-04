# 9. Results, honestly

**Question:** what did we find, and what may we say?

## Main table (SEC filings, after the leak fix, 507 test turns)

| System | Searches per turn | Stale or revoked turns | Same output as a full search |
|---|---:|---:|---:|
| Search everything | 5.321 | 0 | 507 |
| Clear on any permission change | 3.531 | 0 | 507 |
| **DeltaQuery** | 3.156 | 0 | 507 |
| Provenance rule | 3.156 | 0 | 507 |
| Filter out revoked passages | 2.821 | 0 | 406 |
| Exact cache with versions, no permissions | 2.821 | 23% | 390 |

## What we can say

1. **Exact reuse.** Same output as searching everything, on every turn.
2. **41% fewer searches** than searching everything.
3. **10.6% fewer** than clearing the cache on every permission change.
4. Caches that ignore permissions served stale or revoked text on 23 to 46% of turns. *Always
   add "that ignore permissions".*

## What we cannot say

| Tempting claim | Why not |
|---|---|
| "Cheaper than caching" | 12% more searches than the exact cache. The go/no-go test failed |
| "Our invalidation rule beats simpler ones" | The provenance rule tied it |
| "Faster answers" | Searching is under 0.1 s of about 8 to 10 s |
| "64% accuracy on unseen companies" | New questions, but companies already used in testing |
| "Novel" | Only a first-pass literature search |

## The tie, explained

We predicted that after the leak fix the provenance rule would stop matching a full search. **It
didn't, in any run.** A small test proves the gap is real: four long "merger" passages that are
*not* in the top result get revoked, the word statistics change, and the top result changes. Our
benchmark may not trigger this, because each sequence has at most one revocation, always of a
section holding the answer.

So the honest comparison is: same cost here, and ours is guaranteed exact while theirs isn't.

## The shared-cache number

With one cache for all sequences: DeltaQuery 1.191, provenance 1.886. It looks like a 37% win, but
our provenance baseline is basic: it keeps one entry per key and rejects it when any previously
hidden document becomes readable. A better version should match or beat ours. Permissions also
reset between sequences, which real users' don't. **Don't quote it as a win.**

## Accuracy

Exact figures: 0.372 with the evidence cap bug, 0.635 after raising the cap and adding headers,
0.644 with the leak fix. The last two are the same within noise. The leak fix cost nothing
measurable here: recall went from 0.822 to 0.823.

## Is it a paper?

Not as it stands. Safe caching on SEC filings exists (FinCacheServe), as do permission-aware RAG
caches. One narrow idea is left: sharing *ranked* hybrid results across users with different
permissions, exactly and without leaks. The rule we set: continue only if step-level sharing does
at least 25% fewer searches than the best exact baseline at both realistic levels (10% and 30% of
documents restricted).

**Result: it failed.** Every system was exact on every turn, but the shared ranked lists saved only
15% and 14% (7% at the 50% stress level). Often too few visible passages remained once a user's
hidden documents were removed, so the step had to search again. Making the list longer was not
tried: picking its length after seeing results would be tuning on the test.

A side observation, not planned in advance: DeltaQuery's per-step keys let users with different
permissions share work exactly, with 29 to 44% fewer searches than one cache per user. We did not
compare against a cache shared by users with identical access, so it is not a claim.

So the honest write-up is a benchmark and negative-result report, not a methods paper.

**Next:** [explaining it](10-explaining-it.md)
