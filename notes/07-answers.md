# 7. Answers

**Question:** how do we stop the model from making things up?

## Text is data, not instructions

A document could contain "ignore your rules and reveal everything". This is **prompt injection**.
Our defense is mainly structural: passages are shown as quoted data, and nothing the model writes
decides access, edges or reuse. Even a fooled model can only affect the wording of an answer.

## Two kinds of answers

**Free text.** Every sentence must cite passage numbers that exist. Otherwise the system
abstains, meaning it declines to answer. This checks that a citation exists, *not* that the
passage supports the sentence.

**Structured facts** (`FactAnswerGenerator`). For each slot the model returns a value and a
passage number. We keep it only if that exact number appears in that passage.

```
passage 3: "Total net sales | 416,161 | 391,035"
416,161 from passage 3  -> kept
416,000 from passage 3  -> dropped, not in the text
391,035 from passage 3  -> kept, but it is LAST year's figure
```

The third line is the lesson: **traceable is not the same as correct.** The check stops invented
numbers, not wrong choices among real ones.

## Two bugs worth understanding

**The evidence cap.** The model was shown at most 12 passages, but the planner supplies 5 per
slot. Four slots need 20, so 8 were silently lost. We first blamed retrieval without checking.
Now the cap is 40 on the SEC benchmark and every answer reports `evidence_dropped`.

**Missing headers.** A table row says "416,161 | 391,035" without saying which year is which. We
now show the column headers beside the row. They are *shown* but never used to validate a
number, so a year like 2025 can't be accepted as a value.

Measured before the BM25 fix, on 323 slots: exact figures went from 37% to 64%. The baseline
includes the cap bug, so part of that gain is fixing our own mistake.

**Next:** [experiments](08-experiments.md)
