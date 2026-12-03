# 10. Explaining it

## One sentence

> It's like Bazel for RAG: when you revise a question, it reruns only the search steps whose
> inputs, document versions or permissions changed.

## Thirty seconds

> People ask follow-ups, like "swap Microsoft for Google". Normal RAG searches everything again,
> and simple caches can serve outdated or forbidden text. DeltaQuery fingerprints each search
> step, including document versions and permissions, and reuses only what is provably still
> valid. On real SEC filings it did 41% fewer searches than starting over, with identical output.
> It didn't beat an exact cache on cost, and a simpler rule tied its invalidation.

## Resume bullets

- Built an incremental RAG runtime in Python (asyncio, SQLite, FastAPI) that reuses search steps
  across follow-up questions; 41% fewer searches than re-running everything on a benchmark of SEC
  10-K filings, with identical output on all 507 test turns.
- Found and fixed an information leak in hybrid search, where hidden documents affected visible
  rankings through BM25 statistics; added regression tests and reran the benchmarks.
- Designed a pre-registered evaluation with permission-aware baselines, and reported negative
  results, including a simpler baseline that tied the design.

Say each only if you can explain it. The code was written with an AI assistant; be ready to say so
and to walk through any part.

## Questions you should expect

**Why not just cache?** A plain cache doesn't know when a source changed or access was lost. On
our data, exact caches that ignore permissions were stale or revoked on 23 to 46% of turns.

**Why not add permissions to the cache key?** That is roughly what we do, but per step: only the
revocations that could affect that step. Using all of them costs 12% more searches.

**Did it beat the baselines?** Full re-run: yes, by 41%. Clearing on permission change: yes, by
11%. Exact cache on cost: no. Provenance rule: tied.

**So why keep your rule?** It's guaranteed exact. The provenance rule isn't, and we have a
counterexample, though our benchmark never hit it.

**What was the hardest bug?** The BM25 leak. Global statistics made results stable and easy to
reuse, which is exactly why it looked fine. It was found by reading security work while checking
whether the idea was new.

**How do you know reuse is correct?** Compare its output with a full run on every turn, plus
tests, plus an error if one signature ever gives two contents.

**Why isn't it faster?** Searching is a small part of the time; the model dominates. It would
matter with slow or paid search.

**Why not trust the model to pick dependencies?** It guesses. The template knows every edge.

**Biggest weakness?** Simulated permissions and one self-built, single-domain benchmark.

**What would you do next?** Real permission data, revocations that don't target the answer, and
new companies nothing was tuned on.

**What did you get wrong?** See the list in [note 8](08-experiments.md). Pick one and tell it well.

## Test yourself

1. Why does fusion use positions instead of scores?
2. Azure is replaced by GCP. Which of the 9 steps rerun, and why does the last one?
3. Why can a validator check be useful when the signature already covers it?
4. Which revocations can change a BM25 result after the fix? And an embedding result?
5. A value appears in its cited passage. Why might it still be wrong?
6. Why is "zero stale turns" not enough to claim we beat the other caches?

Answers: 1. the scales differ (note 4). 2. GCP's two searches, fusion and evidence step, plus the
final merge, whose input changed (notes 3, 5). 3. defense in depth (note 5). 4. any in the domain;
only those in the result or able to enter it when others leave: for a pure revocation, only those
in the result (note 6). 5. last year's column (note 7). 6. permission-aware caches also score zero
(note 9).
