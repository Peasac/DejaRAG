# Glossary

| Term | Meaning |
|---|---|
| **Abstain** | Decline to answer rather than guess |
| **Access scope** | A group of documents a user may be allowed to read |
| **Artifact** | The stored result of one step |
| **Baseline** | A simpler system to compare against |
| **BM25** | Word-matching search that weights rare words more |
| **Bootstrap interval** | A range for a number, found by resampling the data |
| **Candidates / domain** | The passages a search step could return |
| **Canonical form** | One standard way to write equal things |
| **Constraint** | A requirement such as "RPO of zero" |
| **DAG** | Steps joined by arrows with no loops |
| **Deterministic** | Same inputs, same output |
| **Dev / test split** | Data for choosing / data for the final report |
| **Early cutoff** | Stopping a change when a rerun step gives the same result |
| **Embedding** | A list of numbers representing meaning |
| **Epoch** | A message's number; only the newest may commit |
| **Evidence** | A retrieved passage plus where it came from |
| **Exact cache** | Reuses only identical work |
| **Fail closed** | When unsure, refuse or redo |
| **Grounding** | Accepting a model's change only if the message names it |
| **Hash** | A short fingerprint of data |
| **IDF** | How rare a word is |
| **Intent** | The structured form of a question |
| **Operator** | One kind of step (search, fuse, rerank, merge) |
| **Oracle track** | Testing with the correct intent given |
| **Post-filter** | Removing forbidden passages after searching |
| **Pre-registration** | Writing the plan before running |
| **Prompt injection** | Instructions hidden in a document |
| **Provenance** | Where a piece of evidence came from |
| **RAG** | Retrieval-augmented generation |
| **Recall** | The share of what we wanted that we found |
| **Rerank** | Reordering candidates with a second method |
| **Revocation** | Taking access away |
| **RRF** | Combining rankings by position |
| **Semantic cache** | Reuses answers to similar questions |
| **Side channel** | Information leaking indirectly, e.g. through scores |
| **Signature** | The hash of everything a step depends on |
| **Slot** | One (entity, topic) pair in a question |
| **Snapshot** | A fixed version of all documents |
| **Stale** | Based on outdated or revoked text |
| **Top-k** | The k best results |
| **TTL** | Time to live: results expire after a while |
| **XBRL** | Machine-readable tags in financial filings |
