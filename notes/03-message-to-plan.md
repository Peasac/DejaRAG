# 3. From message to plan

**Question:** how does "replace Azure with GCP" become a list of searches, without trusting a
language model too much?

## Step 1: the intent

The model fills in a small form, the **intent** (`compiler/intent.py`):

```
task:        compare
entities:    [aws, gcp]
dimensions:  [disaster_recovery]      # topics or metrics
constraints: []                       # e.g. RPO = 0 seconds
```

- Every field has a fixed list of allowed values, and the model's output is forced to match the
  schema. It cannot invent a field.
- Lists are sorted and deduplicated, so "AWS vs GCP" and "GCP vs AWS" give the *same* intent.
  This is **canonicalization**: one meaning, one form.

## Step 2: grounding

A small model often changes things nobody asked for. So each *change* is accepted only if the
message names it (`compiler/grounding.py`):

| The model proposes | Accepted only if the message |
|---|---|
| add or remove a company | names that company |
| add or remove a topic | uses a word for that topic |
| add a constraint | names the attribute and states the value |

These are plain rules, not another model. A message that names nothing ("check again") keeps
the previous intent and skips the model. On the synthetic benchmark this raised accuracy from
0.71 to 0.96, and to 201/201 on new sequences after one more rule.

Its weak spot: keyword lists can miss phrasing we did not anticipate.

## Step 3: the plan

A template (no model) turns the intent into a **DAG**, a directed acyclic graph: steps with
arrows from inputs to outputs and no loops (`compiler/planner.py`).

```
aws: keyword search ---+
                       +--> fuse --> AWS evidence ---+
aws: embedding search -+                             |
                                                     +--> final evidence
gcp: keyword search ---+                             |
                       +--> fuse --> GCP evidence ---+
gcp: embedding search -+
```

For SEC data there is also a rerank step after fusing.

Why the template matters: **the arrows are known exactly.** Nobody asks a model "does this
depend on that?", so dependencies cannot be wrong because of a bad guess.

Replace Azure with GCP and only the lower half and the final step change. The AWS half is
identical, so it can be reused.

## Step 4: run it

The **executor** runs the graph in layers. Steps in the same layer don't depend on each other,
so they run at the same time (`runtime/executor.py`).

**Next:** [searching](04-searching.md)
