# 5. Signatures and reuse

**Question:** how does a step know its earlier result is still valid?

## Hashing

A hash function turns any data into a short fingerprint. Same data gives the same fingerprint;
different data almost certainly gives a different one. The data must be canonical first (sorted
keys, normalized names, stable numbers), or equal things would look different.

## The signature

Each step's fingerprint covers everything its result could depend on (`runtime/signature.py`):

| Part | Why |
|---|---|
| operator and its version | new code can give a new result |
| parameters | a different query is a different result |
| **hashes of its inputs' contents** | how a change flows downstream |
| document snapshot | the documents changed |
| index and model versions | a different index or embedding model |
| access scope and an access fingerprint | who may see what |
| freshness rule | some results expire with time |

Not included: the step's name in the plan. So the same work is recognized across questions.

**How change flows.** If a search returns different passages, its content hash changes, so every
step that reads it gets a new signature and runs again. If a search runs again but returns *the
same* passages, its content hash is unchanged and later steps can still be reused. Build tools
call this *early cutoff*.

## A hit is only a suggestion

Finding the signature in storage **proposes** reuse. A separate validator then rechecks every
condition (`runtime/validate.py`): may this user read this scope, is any passage revoked, do
versions match, is it fresh? Any doubt means run it again.

Many of these checks repeat what the signature already covers. That is on purpose: if one layer
has a bug, the other still catches it. This is *defense in depth*.

## Storage rules

- Results are never edited. A new version is a new row.
- If one signature ever produces two different contents, the program stops with an error,
  because something we assumed was deterministic was not.

## Epochs: late results

If you send a new message while the last one is still running, the old one must not overwrite
the new one when it finishes. Each message gets a number, the **epoch**. A result commits only
if its epoch is still the latest (`session.py`). The old model call is also cancelled.

## Evidence sufficiency

If you add a requirement ("RPO of zero"), a rule-based check looks for an exact stated value in
passages we already have. Found: skip the extra search. Vague wording such as "under a minute"
never counts. This has only been tested on synthetic data.

**Next:** [changes and permissions](06-changes-and-permissions.md)
