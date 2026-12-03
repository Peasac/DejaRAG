# 8. Experiments

**Question:** how do we know any of this works, without fooling ourselves?

## The two benchmarks

| | Synthetic | SEC filings |
|---|---|---|
| Documents | 40 invented providers | 33 companies, two yearly reports each |
| Updates | generated | real: the next year's 10-K |
| Permission changes | simulated | simulated |
| Correct answers | known by construction | companies' own XBRL tags, checked against SEC data |
| Weakness | too easy: recall reaches 1.000 | one domain; built by us |

Each test is a **sequence**: a question, then revisions, sometimes with a new report or a
revocation between them.

## What we measure

- **Stale-turn rate:** turns citing outdated or revoked text. Must be 0.
- **Retrieval operations per turn:** the cost of searching.
- **Slot recall:** the share of slots whose correct passage was found.
- **Same output as full:** does it return the same passages, in order, as rerunning everything?
- **Exact slot accuracy:** the share of slots answered with exactly the reported figure.

## Two tracks

- **Oracle:** every system gets the correct intent. Differences come from reuse alone.
- **End to end:** the real model reads messages and writes answers.

## Baselines

A result means nothing without a fair opponent. Ours: rerun everything, exact caches (with and
without version checks), a semantic cache, and, added late, **caches that handle permissions**.
We should have had those from the start: before, "our system is safe and theirs isn't" compared
us only with caches that never tried.

## Habits that keep you honest

1. **Write the plan first** (*pre-registration*): hypothesis, metric, decision rule.
2. **Separate dev and test data.** Choose on dev, report on test.
3. **Report intervals.** A *bootstrap* resamples the sequences many times to show how much the
   number could vary.
4. **Predict, then compare.** Several of our predictions were wrong, and we say so.
5. **Correct in public.**

## Mistakes we made

- Chose "no context prefix" using test data, so later test numbers are not fully held out.
- Blamed retrieval for missing answers without checking; the cap was a likely cause.
- Quoted one result as both 42% and 39% (mean per turn, and pooled) without saying so.
- Lacked permission-aware baselines for a long time.
- Assumed global statistics were harmless because they kept results stable.

## Pooled or per turn?

Turn A: 1 of 2 slots right. Turn B: 2 of 6 right. Per turn: (50% + 33%) / 2 = 42%. Pooled: 3 of
8 = 37.5%. Both are valid; pooling gives big questions more weight. Say which one you use.

**Next:** [results](09-results.md)
