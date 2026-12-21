# DejaRAG — Project Spec

> **Renamed (2026-12-08): DeltaQuery is now DejaRAG** (package `dejarag`). The hash domain string stays `deltaquery` so every stored signature and id stays valid; result logs and reports dated before the rename name the system `deltaquery`, and the report loader maps it. The benchmark keeps its name, DeltaBench.

> Dependency-aware incremental retrieval over heterogeneous knowledge structures.
> Status: **proposed architecture. Novelty and performance are not yet established.**

## 1. Core Idea
Treat RAG as a **stateful execution engine**, not a fresh search per question. Compile each information request into a reusable retrieval plan (a DAG). When the user revises the question, diff the new plan against the old one, keep valid evidence, and recompute only the operations whose results are no longer valid.

## 2. Research Question
Can dependency-aware reuse across revised natural-language queries reduce retrieval and reasoning cost **at matched answer accuracy**, compared with:
1. full re-execution,
2. exact subquery (operator) caching,
3. semantic caching?

**Decisive test:** beat exact operator caching, not just naive RAG.

## 3. Deliverables
- Open-source Python retrieval runtime + SDK
- Multi-retriever adapter interface
- Versioned, immutable evidence store
- Interactive execution trace UI (executed / reused / invalidated / removed nodes)
- **DeltaBench**: benchmark of evolving-question sequences

## 4. Scope
| Tier | Content |
|---|---|
| Primary contribution | Incremental retrieval-plan reconciliation and safe evidence reuse |
| MVP | Text conversations; lexical (BM25), dense, document-tree retrieval |
| Extension | Graph/SQL operators, source updates, real-time voice |
| Non-goals | Generic chatbot, supporting every retrieval engine, replacing PageIndex or any vector DB |

## 5. Worked Example (acceptance scenario)
Frozen corpus of fictional cloud-provider docs.

| Revision | Intent change | Expected behavior |
|---|---|---|
| Q1 | compare(AWS, Azure, feature=DR) | Execute A (AWS), B (Azure), D (compare), E (generate) |
| Q2 | replace(Azure, GCP) | Reuse A; remove B; execute C (GCP); recompute D, regenerate E |
| Q3 | add_constraint(RPO == 0) | Check evidence sufficiency; expand retrieval if coverage inadequate; recompute extracted claims |
| Q4 | add_dimension(pricing) | Add pricing nodes; keep compatible DR evidence; apply freshness policy to prices |

Rules: reusable evidence ≠ reusable final answer. Unrelated query → full execution fallback. Every answer cites exact source spans.

## 6. Architecture (8 layers)
1. **Intent compiler** — query + prior intent → typed entities, predicates, scope, output requirements
2. **Logical planner** — DAG of retrieval, extraction, filter, join, fusion, synthesis operators
3. **Reconciler** — match old/new nodes by canonical signature; propagate changes
4. **Executor** — async, concurrent independent nodes; cancel obsolete work; enforce budgets
5. **Retriever adapters** — BM25, dense, doc-tree (later graph, SQL) behind common contracts
6. **Evidence store** — immutable source spans, result manifests, dependency edges, versions
7. **Validator** — freshness, access scope, evidence coverage, claim support
8. **Answer generator** — cited answer from valid evidence; abstain if insufficient

Principles: single process first (SQLite/Postgres); Redis only for distributed state/cancellation; planner, executor and evidence model independent of UI and LLM vendor.

## 7. Evidence Contract (the hard part)
```
Node { id, operator, canonical_parameters, input_ids, source_snapshot,
       index_version, model_version, access_scope, freshness_policy, output_contract }
Evidence { source_id, source_version, span, content_hash, retrieval_node_id,
           score, extracted_claims, coverage_type, created_at }
```
- Signature = content-addressed hash over canonical params + input artifact hashes + relevant versions.
- **Never** declare equivalence from embedding similarity alone. A semantic matcher may *propose* reuse; conservative validation must *approve*.
- Deterministic operators: exact equivalence testable. LLM operators: evaluate statistically, never claim strict equality.

### Reuse rules
| Change | Action |
|---|---|
| Entity replacement | Remove obsolete branch; execute new branch; recompute dependent joins |
| Added constraint | Check sufficiency of existing evidence; expand retrieval if needed |
| Source/index update | Invalidate dependents or rerun on new snapshot |
| Permission change | Reauthorize every reused artifact; never share across tenants |
| Changed rank fusion | Recompute fusion over current candidate sets |
| Model/prompt change | Invalidate affected generated artifacts |

### Fallback policy
Invalid compiler output, unclear scope, unknown freshness, or unprovable sufficiency → rerun branch or whole plan. **Fail closed on access control.**

## 8. Algorithm Sketch
`revise(session, text)`: compile intent → build + validate DAG → for each topological layer, resolve nodes concurrently (signature lookup → validate → reuse or execute+store) → grounded generate → if epoch superseded return `superseded()`, else commit. Dependencies come from the plan, never from LLM prose. Cancel removed nodes; suppress late results from old epochs. Production needs transactions, timeouts, error handling.

Objective: minimize cost (latency, tokens, compute) subject to evidence validity and quality threshold. MVP uses a rule-based policy; learned reuse policy is a later experiment.

## 9. Tech Stack
| Component | Choice |
|---|---|
| Runtime | Python 3.11+, FastAPI, asyncio, Pydantic |
| Lexical / dense | BM25 + FAISS/Qdrant (OpenSearch optional) |
| Doc tree | Simple heading/page tree; PageIndex adapter later |
| Embeddings | BGE-M3 or smaller local model |
| Persistence | SQLite (MVP) → PostgreSQL; Redis optional |
| Generation | Hosted LLM with structured output; local optional |
| UI / tracing | Next.js, DAG visualization, OpenTelemetry |
| Testing | pytest, frozen corpus, deterministic operator fixtures |

## 10. Repository Layout
```
dejarag/
  compiler/    # intent schema, plan builder
  runtime/     # DAG, scheduler, reconcile, cancellation
  operators/   # bm25, dense, tree, fusion, extraction
  evidence/    # artifact store, provenance, validity
  api/         # sessions, query, trace endpoints
  eval/        # benchmark, baselines, metrics
  web/         # plan diff + evidence inspection
  tests/       # correctness + security fixtures
```

## 11. API
```
POST /sessions
POST /sessions/{id}/queries   {text, expected_version}
GET  /sessions/{id}/plans/{version}
GET  /sessions/{id}/trace
GET  /evidence/{id}
```
Each query returns answer, citations, plan version, trace ID. Report reused vs executed node counts, and retrieval time separately from generation time.

SDK target:
```python
session = runtime.session(scope="demo_corpus")
first = await session.ask("Compare AWS and Azure DR")
nxt = await session.ask("Replace Azure with GCP")
print(nxt.trace.reused_nodes, nxt.trace.executed_nodes)
```

## 12. Build Phases
1. **Deterministic core** — frozen corpus with stable source IDs + version hashes; typed operators; DAG executor; hand-authored plans. Test: full vs incremental execution yield identical artifacts.
2. **Retrieval adapters** — BM25 + dense on a shared source-span representation; doc-tree adapter; fusion kept separate (depends explicitly on both candidate lists); versioned index snapshots.
3. **NL revisions** — structured-output intent compiler (entity replace / add constraint / change dimension), schema-validated; build subqueries from intent slots, not free LLM rewrites.
4. **Correctness & DX** — provenance, permissions, freshness, eviction, fallback, trace UI, Python SDK.

### Minimum acceptance tests
- Identical query reuses valid artifacts
- Unrelated query triggers new execution
- Changed entity invalidates only dependent branches
- Stricter constraint triggers retrieval when coverage is inadequate
- Changed source and revoked permission prevent stale reuse
- Late results from superseded requests cannot be committed

## 13. Evaluation (DeltaBench)
- 200–500 revision sequences with gold intent slots, evidence spans, expected answer changes; human-validate a subset; held-out split by topic/document family.
- **Baselines:** full re-execution (same planner), exact operator cache, semantic cache, conversational hybrid RAG, vectorless tree, agentic/local-repair.
- **Data sources:** QReCC / TREC CAsT, FinanceBench, HotpotQA / MuSiQue (not native revision benchmarks — construct and validate revision sequences).
- **Metrics:** answer accuracy, evidence recall, citation support, stale-reuse rate, retrieval ops, tokens, P50/P95 latency, storage overhead; split by revision type and cold/warm cache.
- **Ablations:** canonicalization, dependency propagation, sufficiency checks, source-version checks.
- **Protocol:** fix corpus, model, budgets, hardware, concurrency; repeated trials with uncertainty intervals; compare quality at matched cost and cost at matched quality.
- **Hypotheses (not results):** ≥25% lower retrieval latency on revision-heavy workloads, ≤1 pp accuracy loss, near-zero stale reuse.

## 14. Risks & Mitigations
| Risk | Mitigation |
|---|---|
| False reuse | Conservative signatures, sufficiency checks, full-execution fallback |
| Planning overhead | Lightweight templates; measure compiler cost |
| Stale data | Snapshots, TTLs, version checks |
| Prompt injection | Retrieved text is data; validate tool calls; authorization outside the model |
| Cache growth | Tenant-scoped quotas and eviction |
| Gains are just caching | Go/no-go gate (below) |

## 15. Voice Extension (post-MVP, optional)
Streaming ASR partials → speculative branches, cancellation on revision, retained compatible evidence, claim gate holding unsupported factual speech. Extra constraints: partial transcripts/ASR uncertainty, strict deadlines, barge-in, audio can't be retracted. Not a prerequisite.

## 16. Prior Art to Verify Before Claiming Novelty
PageIndex, Self-RAG (2310.11511), Adaptive-RAG (2403.14403), GraphRAG (2404.16130), RAPTOR (2401.18059), PlanRAG / Doctor-RAG / LedgerRAG (verify exact papers), database incremental view maintenance, semantic caches. Underlying techniques are established; the contribution is their evaluated application to evolving NL retrieval plans with explicit sufficiency + provenance.

## 17. Schedule (6 weeks, indicative)
| Week | Goal |
|---|---|
| 1 | Corpus, baselines, typed DAG |
| 2 | Lexical/dense adapters, artifact signatures |
| 3 | Revision compiler, incremental execution |
| 4 | Tree adapter, validity checks, trace UI |
| 5 | Benchmark + baseline comparisons |
| 6 | Ablations, failure analysis, paper draft |

## 18. Go / No-Go
Proceed to a paper **only if** the engine beats exact operator caching on meaningful revision workloads with preserved quality. If gains are all plain caching, or compiler overhead dominates, narrow the claim or pivot to **evidence sufficiency** as the contribution.

## 19. Implementation Decisions Log
**Phase 1 (deterministic core)**
- Signature excludes the plan-local node id; includes operator version, freshness policy and output contract in addition to the §7 fields (conservative: more fields → fewer false hits).
- `Evidence.created_at` is bookkeeping, not identity: `evidence_id` hashes every other field. `artifact_hash` = hash(output contract, ordered evidence ids).
- BM25 canonical query = sorted set of tokens. Scoring depends only on that set, so differently phrased queries with the same token set are *provably* the same computation (exact, not similarity-based).
- A deterministic `merge` operator (dedup-concat in declared input order) stands in for the compare/join node until fusion (Phase 2) and extraction exist. It is not rank fusion.
- Reuse requires a signature hit *and* a validator pass (scope, snapshot, index/model version, inputs). Any mismatch re-executes.
- Store is insert-only (UPDATE blocked by triggers). Re-storing a signature with different content raises `DeterminismViolation`, so every `reuse=False` run on a populated store doubles as a determinism check. DELETE stays allowed for future eviction.
- Plans may not mix access scopes across edges; BM25 filters on exact scope equality (fail closed).

**Phase 2 (retrieval adapters)**
- Shared span format = `PassageSet` (corpus snapshot + chunker version). BM25 and dense index exactly these passages, so evidence for the same text is byte-identical in (source_id, source_version, span, content_hash). Scope/entity filtering lives there too (exact scope match, fail closed).
- Dense: vendor-neutral `Embedder` protocol; `model_version` is part of the index version and every dense signature. Exact cosine search (no FAISS yet): at fixture scale it is cheap and has no ANN approximation that could differ between full and incremental runs. FAISS/Qdrant later = new index version.
- Tests use `HashingEmbedder` (char-trigram feature hashing): deterministic, offline, **not semantic**; never report it as a dense-model result. A real model (BGE) is not wired in yet.
- Dense query canonicalization is only NFC + whitespace collapse (a real model may be case/punctuation sensitive). BM25 keeps the stronger token-set canonicalization because its scoring provably ignores order and case.
- Fusion = RRF operator over ≥2 explicit `ranked_passages` inputs, summed in declared input order; emits new `fused` evidence rows (score and retrieval_node_id differ) on the same spans. Rejects inputs whose spans disagree on source_version/content_hash.
- Versioned snapshots: the executor routes each node by (operator, source_snapshot, index_version, model_version); several snapshots may be registered at once. A plan naming an unregistered snapshot is rejected, never routed to the "closest" one. Invalidation is snapshot-level for now: any source change re-runs every retriever on the new snapshot (conservative; per-document invalidation is later work).
- Note for real embedders: GPU/batch nondeterminism would surface as `DeterminismViolation` on re-execution. If that happens, dense must be treated as a statistically-evaluated operator (spec §7), not silently tolerated.

**Phase 3 (NL revisions)**
- LLM access goes through one `StructuredLLM` protocol (`dejarag/llm/`). Ollama client is stdlib HTTP (no SDK), temperature 0, seed 0, thinking off; `model_version` = `ollama/<name>@<digest>` so a re-pulled model is a different version.
- The LLM returns the **complete** updated intent (task, entities, dimensions, constraints) under a JSON schema with closed vocabularies (entity enum injected from the corpus). It does not emit edit ops: small models were more reliable at restating a full object than at choosing ops, and the revision type is then computed exactly by `diff_intents` (replace/add/remove entity, add/remove dimension or constraint, change task).
- The prompt contains only the user's message and the prior intent JSON, never retrieved text. Invalid output → one retry → `CompileError`; the session then executes nothing.
- Plans come from slot templates (`compiler/planner.py`): per entity × (dimension | constrained attribute) a bm25 + dense → rrf branch, an entity merge, and a final merge. Entities/dimensions/constraints are sorted, so "AWS vs Azure" and "Azure vs AWS" are the same plan.
- Reuse safety does not depend on the LLM: a wrong intent yields a wrong *plan* (a quality error, measurable in DeltaBench), never a stale *reuse*, because reuse is still exact-signature + validator.
- Constraints currently always add targeted retrieval for the constrained attribute (conservative). Evidence-sufficiency checks that could skip it are not implemented yet.
- Live smoke check of the §5 sequence (single run each, temperature 0; not an accuracy measurement): `qwen3.5:4b` produced 4/4 expected intents; `llama3.2:3b` produced 2/4 (added unrequested RPO/RTO constraints on "Replace Azure with GCP"; re-added Azure on "Also compare pricing"). Default model: qwen3.5:4b.

**Phase 4 (correctness & DX; trace UI pending)**
- Access: `AccessPolicy` (grants per principal, revoked sources per scope, version per scope). The executor checks the principal against every scope in the plan before any reuse or execution; the scope's policy version is in every signature; retrievers exclude revoked sources; the validator re-authorizes each reused artifact (principal scope, policy version, no revoked source cited); the executor asserts no revoked source in new artifacts and refuses buggy operators. Coarse on purpose: any revocation in a scope invalidates all of that scope's artifacts (extra recompute only). Known gap: BM25 IDF statistics still include revoked passages (scores, not content).
- Freshness: `ttl` policy with `max_age_s`, measured from last computation *or re-verification* (re-executing with identical content renews it). The planner puts pricing retrieval on a 24h TTL. Unknown freshness → recompute.
- Eviction: per-scope LRU quota. Safe by construction under content addressing: evicted nodes recompute to the same hash. Orphaned evidence is dropped. `artifact_usage` is the only mutable table (bookkeeping only).
- Provenance: `get_evidence(id)`, `lineage(signature)` (inputs first; evicted ancestors reported as missing). Answer citations carry evidence id, source version, span and the verified quote (content hash re-checked).
- Fallback: a stored artifact that fails its integrity check is treated as a miss and recomputed (trace reason `corrupt`). A compile failure executes nothing.
- Epochs: each `ask` cancels the in-flight one; a turn commits only if its epoch is still current at completion, even if the old work ignored cancellation. `expected_version` gives optimistic concurrency. Stored artifacts from superseded work are kept (content-addressed, valid); only session state is guarded.
- Answers: generated outside the DAG and never cached. Evidence is presented as delimited, quoted data. Each sentence must cite in-range evidence; otherwise retry once, then abstain. The generator receives a question rendered deterministically from the intent plus the latest message (a revision like "Replace Azure with GCP" is not a question by itself).
- Schema field order matters under constrained decoding: with `abstain` first, qwen3.5:4b abstained on clearly sufficient evidence (2/2 probes); with `sentences` first it answered with correct citations (live test passes). Prompt version `answer-v2`.
- Live (qwen3.5:4b, single runs): §5 Q1–Q2 via the SDK, both answered with valid citations; reuse observed on Q2. Observed retrieval-quality issue: the DR branch also surfaces pricing passages that mention replication (a planner/query-template matter for DeltaBench, not a runtime bug).

**Phase 4b (API + trace UI)**
- FastAPI app (`dejarag/api`) implements §11. Authentication is a placeholder: the principal comes from an `X-Principal` header and the dev server binds to 127.0.0.1 only. Authorization is real: sessions are private to their creator (others get 404), every request re-checks the scope grant, and `GET /evidence/{id}` serves evidence only if the caller can read a scope referencing it and the source is not revoked there (404 otherwise, so absence and denial look the same).
- Trace UI (`web/`, Next.js): layered plan graph with executed / reused / removed-since-previous nodes, node inspector (operator, status, refusal reason, freshness, signature, params, verified evidence quotes), answer with citation chips that highlight the nodes carrying that evidence, per-turn revision ops and compile/retrieval/generation timings. The page proxies `/api` to the local API, so the browser never talks to it cross-origin.
- Found while testing live: (1) Enter bypassed the disabled Send button, letting a second question supersede the first; the textarea is now read-only and submits are blocked while a request is in flight. (2) The Next dev proxy's ~30s default timeout cut off a slow local-LLM request that the server then committed, so UI and server versions diverged; the proxy timeout is now 300s and the UI resyncs from `GET /trace` after any failed ask. (3) Cancelling a superseded request cannot abort its in-flight Ollama HTTP call (it runs in a worker thread), so the next request queues behind it in Ollama. Correctness is unaffected (the late result never commits), but latency is: real cancellation needs an async HTTP client. Not fixed yet.
- Observed: a second session in the same scope reused every artifact computed by an earlier session (shared store, same signatures), as designed.

**Phase 5 (DeltaBench, synthetic first)**
- Dataset `bench/deltabench-synth-v1/` (deterministic; manifest has seeds and SHA-256): 40 invented providers × 5 topics × 3 paragraphs; snapshot v1 changes DR and pricing facts for 12 providers; 300 sequences / 1,507 turns; dev/test split by provider family. Fact paragraphs are gold. Revision kinds: replace/add/remove entity, add/remove dimension, add/remove constraint, repeat, unrelated, and two world events (source update → v1; revocation of a document the current question uses) followed by re-asking. remove_* kinds are rare (13–16 each). Not human-validated.
- Oracle track (gold intents; differences are reuse only). Systems: dejarag, full, exact_naive, exact_versioned (decisive), semantic@0.95, conv_hybrid; ablations abl_no_deps, abl_no_versions, abl_dq_keys (dejarag's key design in an in-memory dict). Not implemented: tree baseline (no tree adapter), agentic repair, sufficiency ablation (no sufficiency feature). TTL events excluded: in a fully snapshot-versioned world TTL is redundant.
- Results, cold start, 3 trials (`results/deltabench/report-20261125T025159Z-87ed3d.md`): dejarag uses 0.61× the retrieval ops of full re-execution but 1.19× [1.17, 1.22] those of exact_versioned. The entire excess is on revocation turns (policy version in every signature → whole-scope recompute); on every other kind op counts are identical. Stale-turn rate: dejarag 0.000, exact_versioned 0.217, exact_naive 0.326, semantic 0.189. Recall equal across planner-based systems (0.844); conv_hybrid 0.282; abl_no_deps 0.216 (dependency propagation is necessary).
- Latency: dejarag is 3.1× exact_versioned and 1.13× *slower than full re-execution*. abl_dq_keys (same keys, in-memory) is 1.08×, so the overhead is the SQLite store and thread hops, not the reuse logic. At this corpus size retrieval is sub-millisecond, so reuse cannot pay for any store access.
- Warm start (one store across sequences): ratio vs exact_versioned widens to 2.65× because each sequence's revocation yields a distinct policy version, isolating its artifacts. Stale: dejarag 0.000, exact_versioned 0.251.
- Planner recall ceiling 0.844: with fused_k=3, the DR branch sometimes ranks the pricing fact paragraph (which mentions "disaster recovery") above the RPO paragraph. Same for all planner systems; data left unchanged to avoid tuning the benchmark to the system.
- **Go/no-go (§18): no-go for a cost claim.** DejaRAG does not beat exact operator caching on cost; its cost equals a policy-aware exact cache (abl_dq_keys). What it does show is zero stale reuse where version- or policy-unaware caches serve stale or revoked evidence on 19–33% of turns. Per §18 the claim should narrow to safe reuse / evidence validity (and evidence sufficiency, not yet built). Two cost levers remain untested: precise revocation invalidation (only artifacts citing the revoked source) and an in-process cache in front of SQLite.
- E2E track (qwen3.5:4b, 10 sequences / 51 turns, single run; `results/deltabench/report-e2e-20261125T030020Z-a0fa90.md`): intent exact match 0.471, plan-equivalent match (ignoring `task`, which the planner does not use) 0.647, answer fact recall 0.604, citation precision 0.397 (against fact paragraphs only, so citing an overview paragraph counts as imprecise), abstain 0.059. Median per turn: compile 3.9 s, retrieval 0.013 s, generation 10.4 s, so retrieval reuse is irrelevant to end-to-end latency with a local LLM.
- Compiler failure modes: (1) neutral follow-ups ("Check again with the latest documents", "Show that again") flip `task` compare→describe (19/51 turns; plan unaffected); (2) on some neutral turns the model replaces the providers with the first entries of the 40-name entity enum (e.g. ardor, arthas, delmora, delwick): a degenerate constrained-decoding output, and it then propagates to later turns; (3) "RPO of zero" often also adds the disaster_recovery dimension (defensible reading; gold says no); add_constraint plan match is 0.125. The earlier 4/4 smoke result on the 3-provider fixture did not generalize to a 40-provider vocabulary. Mitigations to test: carry the prior intent forward unchanged when the model output only reorders the enum or the message contains no slot words, few-shot examples for neutral follow-ups, a larger model.

**Phase 5b (the two untested cost levers)**
- Lever 1, precise revocation invalidation: `Operator.access_dependencies` returns the revoked sources a node's own result can depend on. Retrievers: revoked ∩ their candidate domain (scope + entity filter), sound because BM25/dense scores of a passage do not depend on which *other* passages are excluded. Fusion/merge: none (inputs' hashes carry it). Default for any other operator: all revocations (conservative). The node signature carries a fingerprint of exactly that set; coarse mode (`precise_access=False`) reproduces the old scope-wide policy version exactly. Safety tests: incremental == full re-execution after revoking each of several sources, and after restoring a source that was revoked at compute time; both mutation-checked (a retriever that under-reports its dependencies fails them).
- Lever 2, in-process read-through artifact cache in `EvidenceStore` (safe: artifact rows are immutable; eviction purges entries) plus buffered usage writes (flushed in batches, before eviction, and on close). A validated in-memory copy survives later disk corruption; corruption is detected on the next cold load.
- Results, cold (`report-20261125T033551Z-e08d61.md`): retrieval ops vs exact_versioned 1.091× [1.080, 1.103] (was 1.191×); the residual is the re-run of the branch a revocation actually touches (2.44 ops/turn on revoke turns vs 5.10 coarse, 0 for exact_versioned, which serves the revoked document). Latency 2.36× exact_versioned (was 3.1×) and now 0.85× full re-execution (was 1.13×). Lever effects in isolation: precise access 0.92× ops; memcache 0.82× latency. abl_dq_keys (same keys, in-memory dict) is 1.04× exact_versioned latency, so the remaining latency gap is SQLite writes on execution.
- Warm (`report-20261125T034104Z-867d45.md`): ops 1.53× exact_versioned (was 2.65×), latency 1.78× (was 3.7×). exact_versioned's lower count here partly comes from reusing artifacts other sequences computed while a source was revoked, which lowers its recall (0.825 vs 0.844) on top of its 0.251 stale-turn rate.
- **Go/no-go unchanged: no-go for a cost claim.** With both levers DejaRAG approaches but does not beat exact operator caching on cost, as expected: exact reuse is the floor for any signature-based system. Its distinct result remains safety (0 stale or revoked evidence vs 19–33% of turns for unaware caches) at a small, now-quantified cost premium. Next per §18: pivot to evidence sufficiency.

**Phase 6 (evidence sufficiency, the §18 pivot)**
- Claims: `operators/claims.py`, versioned regex extractors for typed exact values (`rpo=30s`, `rto=900s`). Hedged or approximate statements ("typically under one minute", "about thirty seconds", "of zero" with no unit) yield no claim; no claim means not covered, which means retrieve. No LLM is involved in the decision.
- Plan shape: for each constrained attribute, `{e}__{attr}__check` (`claim_check` over the entity's topic branches, no retrieval) plus the targeted retrieval branch gated by `Node.skip_if_nonempty`. Gated-off nodes get status `skipped` and an empty output. The gate's *decision*, not its content, is in the gated nodes' signatures, so a retrieval branch that stays needed across revisions is reused. (A first single-node design re-ran the targeted retrieval whenever topic branches changed; the Q4 test exposed it.)
- Safety: full == incremental with gates; revoking the covering source flips the gate and retrieval runs without it; the checks are mutation-tested (treat-anything-as-covering, never-covering, gate-ignored all fail tests). The §12 test "stricter constraint triggers retrieval when coverage is inadequate" now holds in both directions (adequate → skipped, inadequate → retrieved).
- Results, cold (`report-20261125T040221Z-f33dd6.md`), dejarag vs dq_no_sufficiency (same runtime, always-retrieve planner): retrieval ops 0.974× [0.964, 0.982] overall and −15% on add_constraint turns (4.26 → 3.61), but evidence recall 0.844 → 0.830 overall and 1.000 → 0.934 on add_constraint turns. **Not matched quality**: it misses the ≤1 pp hypothesis overall. Cause: the targeted constraint retrieval was incidentally recovering gold passages the topic branches missed (e.g. the RTO paragraph), and only 3/40 providers' DR branch surfaces their exact-RPO paragraph (with fused_k=3 the pricing paragraph often outranks it). Sufficiency is only as good as the base branches' recall.
- Sufficiency is orthogonal to caching: every planner-based system running these plans gets the same savings (exact_versioned too), so it does not change the comparison with exact operator caching (dejarag/exact_versioned ops 1.092×, stale 0.000 vs 0.217).
- Honest reading: as built and on this benchmark, sufficiency is a cost/quality trade-off, not a free win. Untested next steps: raise base-branch recall (DR template including RPO/RTO terms, larger fused_k) and re-measure both rates, being explicit that this is a post-hoc planner change; require coverage of every claim type a topic's gold implies before skipping (domain knowledge); evaluate on a real dataset.

**Phase 7 pre-registration (written before any run): planner v2 for base-branch recall**
- Motivation: Phase 6 showed sufficiency depends on base-branch recall. Changing templates after seeing results risks fitting the benchmark, so: candidates and rule are fixed here; selection uses the dev split (providers 0–19) only; the held-out test split (providers 20–39) is reported for the chosen variant.
- Candidates: A = current templates, fused_k=3 (control); B = DR query + "recovery point objective RPO recovery time objective RTO"; C = fused_k=5; D = B + C.
- Rule: maximize dejarag evidence recall on dev (cold, 1 trial; recall and op counts are deterministic); if within 0.005 of the best, prefer fewer retrieval ops per turn. Report for the chosen variant vs A on test: recall, retrieval ops, and the sufficiency effect (dejarag vs dq_no_sufficiency).

**Phase 7 results (planner v2, per the pre-registration above)**
- Dev split (selection), dejarag recall / retrieval ops per turn: A 0.829 / 3.258, B 1.000 / 3.155, C 1.000 / 3.110, D 1.000 / 3.110. B, C and D tie on recall, so the rule prefers fewer ops; C and D then tie exactly (2,354 ops). **The pre-registered rule had no further tie-break**; C was chosen post hoc as the simpler single change. The rule also ignored evidence size: C and D return ~56% more passages per turn than A/B (13.1 vs 8.4), i.e. more generation tokens. B is therefore reported as a sensitivity analysis.
- Held-out test split, variant C (`report-20261125T041634Z-0fa559.md`, 3 trials): recall 1.000 with and without sufficiency; sufficiency cuts retrieval ops to 0.931× [0.911, 0.951] overall and from 4.18 to 2.50 per turn on add_constraint turns (−40%). Dev agrees (0.931×), so no sign of selection overfit. Variant B on test (`report-20261125T042537Z-3a1afd.md`): recall 1.000 both, ops 0.952× [0.934, 0.969], add_constraint 4.18 → 2.97, at A's evidence size.
- Control A on the same test split (`report-20261125T042613Z-3b87ef.md`): sufficiency recall 0.832 vs 0.847 without (add_constraint 0.939 vs 1.000) for 0.973× ops, i.e. the Phase 6 trade-off reproduces on held-out data, and the change between A and C is attributable to the planner fix.
- So with adequate base-branch recall, evidence sufficiency reduces retrieval at matched recall on this benchmark: the Phase 6 recall loss came from the base branches, not from the check. Caveats: (1) the synthetic benchmark is now saturated (every planner-based system reaches recall 1.000), so it cannot discriminate retrieval quality any further; (2) the planner change was made after seeing results (mitigated by pre-registration and the held-out split, not eliminated); (3) sufficiency is orthogonal to caching, so dejarag vs exact_versioned is unchanged (1.09× ops, 0 vs 0.21 stale). A real dataset is now the binding constraint on any further claim.
- Default planner remains variant A in code (`PlannerConfig` defaults); variant C is selected via `--planner C` for benchmarks. Switching the library default is a separate decision.
- Update (Phase 13): the library default is now variant C (`PlannerConfig.fused_k=5`). Every benchmark variant pins `fused_k` explicitly, so `--planner A` still reproduces the published A run turn for turn (1,500 test-split rows, 0 mismatches); the CLI default stays `--planner A` so documented commands keep their meaning.

**Phase 8 (compiler grounding), written before the live run**
- `compiler/grounding.py`: each change the LLM proposes relative to the prior intent is approved only if the message names it (entities by name; dimensions and constraint attributes via small keyword lists; constraint values must be stated). A message naming ≥2 new providers and none of the prior ones is a new question. Messages naming no slot carry the prior forward without a model call. `task` is derived from the entity count. A fresh question naming no provider fails with CompileError. Ungrounded changes are dropped (retrying at temperature 0 repeats the output). Unit fixtures reproduce each Phase 5 failure mode.
- Evaluation plan: compile-only track (`python -m dejarag.eval compile --compare --n 40`), grounded vs ungrounded on the same 40 sequences (sequence seed 11), qwen3.5:4b, one run each; report exact and plan-equivalent match by revision kind, errors, and model-call rate. Known bias: the keyword lists match the benchmark's message templates by construction, so the gain partly reflects template overlap; real user phrasing will hit lexicon misses. Any later change to the lexicons must be evaluated on a fresh sequence seed, not these sequences.
- Results (`results/deltabench/report-compile-grounded-20261126T110749Z-2b2c62.md`; same 40 sequences / 206 turns, qwen3.5:4b, one run each): plan-equivalent match 0.709 → **0.961**, exact match 0.432 → 0.961, 0 compile errors either way; the model is called on 138/206 turns (neutral follow-ups skip it). Largest gains: add_constraint 0.118 → 0.941, the post-event "check again"/repeat turns 0.60–0.65 → 0.91–0.96, add_entity 0.786 → 1.000. Caveats: template overlap (see above); single run; synthetic phrasing.
- Remaining errors: all 8 trace to 2 first errors where, in a new question naming two providers, the model omitted one; grounding only removes ungrounded changes and never adds omitted ones, so the omission propagates. Candidate next rule: a provider named in a new question must be included. Per the rule above, it must be evaluated on a fresh sequence seed.

**Phase 9 (real data: FinanceBench feasibility)**
- Fetched only the open sample's two JSONL files (~1 MB, CC BY-NC 4.0; `data/` is gitignored, not redistributed; cite Islam et al. 2023, arXiv 2311.11944). No PDFs.
- Findings: 150 questions (50 metrics-generated, 50 domain-relevant, 50 novel-generated), 32 companies, 84 documents, 168 distinct gold evidence pages. **No metrics-generated template is shared by two companies**, so no "replace entity, same metric" revision pairs with gold for both turns exist in the open sample. 29 companies have ≥2 questions, but those are unrelated free-form questions (multi-step ratios), not slot edits, and they do not map onto closed topic templates. A corpus of only the provided evidence pages would be almost all gold.
- Conclusion: the open sample cannot support DeltaBench-style revision evaluation. Options: (1) request the full 10,231-question set (contact@patronus.ai), whose template questions likely recur across companies and years; (2) use the open sample only as a real-text retriever check (needs the PDFs for distractors; does not test revision/reuse); (3) a conversational dataset (QReCC / TREC CAsT), which requires an open-vocabulary compiler. Recommended: (1).

**Phase 10 pre-registration (written before the run): named providers in a new question**
- Change (`grounding-v2`): in a fresh question, every provider the message names is included even if the model omitted it (note "added named entity"). Revision turns are unchanged. Risk: a provider named in a negated sense ("not X") would be included; that gives a wrong plan, never stale reuse.
- Evaluation: compile track, `--compare`, fresh sequence seed **29** (never used before), 40 sequences, same world seed 7, qwen3.5:4b, one run each. Report plan-equivalent and exact match, errors and model-call rate. Success: grounded ≥ the Phase 8 grounded match (0.961) is *not* required; the question is whether grounding generalises to unseen sequences and whether the "omitted provider" error class disappears. Both outcomes get reported.

**Phase 11: domain configuration (behaviour-preserving refactor)**
- `dejarag/domain.py`: a `Domain` lists topics (name, retrieval query, grounding keywords, optional TTL) and constrainable attributes (name, targeted query, grounding keywords, claim label regex). `CLOUD` reproduces the previous hardcoded values; it is the default everywhere.
- Intent topics/attributes are plain strings validated against the domain in the validation context; the LLM schema enums, compiler prompt, grounding keywords, planner queries/TTLs and claim-extractor labels all come from the domain. `Runtime.create(..., domain=...)` threads it through.
- The claim-check operator version includes a hash of the label patterns for any non-default domain, so coverage decided under one label set is never reused under another; the cloud default keeps its historical version.
- Verified unchanged for cloud: compiler prompt and JSON schema byte-identical to before; offline tests pass; oracle track (planner C, test split, 3 systems) identical turn for turn to `report-20261125T041634Z-0fa559` on every deterministic field (2,250 turn×system rows: ops, recall, stale, evidence counts, executed/reused node lists).
- Not yet general: constraint values are durations in seconds for every attribute; currency/percent units wait for a real dataset to say what is needed.

**Phase 10 results (fresh sequence seed 29, per the pre-registration above)**
- Report `results/deltabench/report-compile-grounded-20261126T164742Z-a61692.md`: 40 new sequences / 201 turns, qwen3.5:4b, one run each. Ungrounded: plan-equivalent 0.706, exact 0.463. Grounded (v2): **201/201 plan-equivalent and exact**, 0 errors; the model is called on 133/201 turns (68 neutral follow-ups carried forward).
- The ungrounded rate (0.706) matches the seed-11 run (0.709), so the new sequences are not easier for the model; grounding's gain held on unseen sequences.
- The v2 rule fired once, on exactly the targeted failure ("Compare Quindor and Ultris on disaster recovery": model omitted Quindor); without it, that first error would have propagated through the sequence. Other interventions: 13 unnamed dimensions and 9 unnamed entities dropped, 7 unrequested removals restored.
- What this does and does not show: it generalises across new provider combinations and sequence structures; it does **not** test new phrasing, because the fresh seed uses the same message templates the keyword lists were written against. 100% here is an upper bound for templated input, not an estimate for real users. Single run.

**Phase 12 pre-registration (written before any paraphrase is collected): new phrasing**
- Data: 15 conversations / 85 messages from sequence seed 29 (greedy selection covering every revision kind; `bench/paraphrase-v1/sheet.md`). A person rewrites every message from a description of its meaning (gold intent and diff), never seeing the benchmark wording or the keyword lists. Gold intents are unchanged.
- Run: `compile --compare --seq-seed 29 --texts bench/paraphrase-v1/sheet.md`, qwen3.5:4b, one run each. Compare with the same 15 conversations in the templated seed-29 run (`compile-*-20261126T16*`).
- Report: plan-equivalent match grounded vs ungrounded, by kind; every grounded miss classified as (a) lexicon miss (grounding blocked a correct model change, or carried forward a message that did change something), (b) model error, or (c) sheet ambiguity. No lexicon change before this report is written; any later lexicon fix is evaluated on a fresh paraphrase set, not this one.

**Phase 12 results (paraphrase track, per the pre-registration above)**
- Writer: no person was available, so ollama/qwen3.5:9b (a different, larger model than the 4B compiler; it never saw the benchmark wording or the keyword lists) filled the sheet from the meaning descriptions only (`bench/paraphrase-v1/sheet-qwen9b.md`). A first pass omitted the "currently:" state lines from the writer's input, and several re-asks referred to stale states; the input was fixed and all 15 were regenerated (not just the bad ones). Checking against the gold meanings only, 3 conversations were still excluded (re-asks naming the wrong providers; reasons and generated text kept in the file). 12 conversations / 67 messages remain.
- Report `results/deltabench/report-compile-grounded-20261126T193508Z-d8e088.md`. Plan-equivalent match on the same 67 turns:

  | | templated wording | paraphrased |
  |---|---:|---:|
  | ungrounded | 43/67 (0.642) | 41/67 (0.612) |
  | grounded | 67/67 (1.000) | **63/67 (0.940)** |

- All 4 grounded misses come from **one** first error, which then propagates: "oops, change that to Quinmora now" (current: Galnix and Isnix). The swap names only the new provider and refers to the old one as "that". The model itself proposed dropping *both* old providers; grounding correctly restored Isnix but also kept Galnix, because a removal must be named. Classification: (a) a grounding-rule miss (anaphoric replacement), compounded by (b) a model error. The failure is in the conservative direction (an extra provider gets retrieved; nothing stale or unrequested is dropped). Ungrounded, the same turn failed outright (invalid intent).
- No lexicon misses for topics or attributes: the writer varied verbs and structure but mostly kept topic words ("disaster recovery", "pricing"/"prices", "RPO"), so this set probes rephrased *actions* more than synonyms. It is a weak test of synonym coverage (e.g. "keys" for encryption, "outage recovery" for DR); a person-written set remains the stronger test. Single run; 67 turns, so the 0.940 has a wide interval.
- Candidate rule (not applied; must be evaluated on a fresh paraphrase set): a replacement verb ("change/switch/swap ... to X") whose old side is a pronoun may remove a prior entity when the model proposes exactly one removal. Today the model proposed two, so even this rule would need care.

**Phase 13: cancellable LLM calls**
- `llm/ollama.py` now speaks HTTP over asyncio streams (stdlib, no new dependency) instead of blocking urllib in a thread. Cancelling the awaiting task or hitting the timeout closes the socket, and Ollama aborts generation on disconnect. Plain http:// only (local Ollama). Response size capped at 16 MB; chunked responses supported.
- Tests: in-process loopback fake server (no network): round trip (plain and chunked), HTTP error, missing content, timeout, and "cancellation closes the connection" (the server observes EOF).
- Live check on qwen3.5:4b (`scratchpad` script, one run): a short request sent right after cancelling a long generation took 2.74 s / 2.87 s with the new client (baseline 2.67 s) vs **39.85 s** with the previous thread-based client, which kept generating for the superseded request.

**Phase 14: EDGAR feasibility (real data while FinanceBench access is pending)**
- Idea: build a revision benchmark from public-domain SEC filings (FinanceBench's own source). Gold values from the XBRL company-facts API; gold *passages* located by the inline-XBRL tags in the 10-K HTML (the block that carries the tagged, company-wide, full-period fact), so no hand labelling. Two fiscal years per company = two snapshots.
- Tooling: `eval/edgar.py` (cached under gitignored `data/edgar/`, 5 req/s, 30 s timeout; contact from `SEC_USER_AGENT`, never stored), `eval/edgar_text.py` (HTML -> paragraph/table-row blocks with tagged facts; hidden sections skipped), `eval/edgar_probe.py`.
- Probe (8 tickers, 2 latest 10-Ks, 8 metrics; 13 filings retrieved): **every metric value the API reports for a filing (92/92) is tagged in that filing's text and agrees with the API.** Coverage by metric: revenue, net income, total assets, diluted EPS 13/13; cash 12/13; operating income 10/13; long-term debt 10/13; R&D 8/13 (absent where companies don't report it, e.g. banks, retailers). Values appear in 3–5 blocks per filing (statements + notes).
- Almost all tagged values sit in table rows (prose: 2 of 92), so gold passages are mostly financial-statement rows such as "Total net sales | 416,161 | 391,035 | ...", which carry no year or units themselves.
- Filings are large: 32k–187k words (1.2k–8.5k blocks) each, so the corpus has real distractors.
- Fetch gaps (fixable, not data problems): XOM's ticker now maps to a new holding-company CIK with no 10-Ks (filings are under the old CIK); JPM's "recent" index starts 2025-11-26 because of filing volume, so older 10-Ks need the paged submission files.
- Conclusion: feasible. Next: builder over ~30 companies with explicit CIKs and paged submissions, finance Domain (metrics as topics), money/ratio constraint values, sequence generator, gold from tags.

**Phase 15: DeltaBench-EDGAR (built), pre-registration written before the test-split run**
- World (`eval/edgar_bench.py`, build in gitignored `data/edgar/bench-v1`, corpus_v1 sha256 prefix e2f0f610a7613702): 34 companies chosen for sector spread before looking at data; WFC dropped (financial statements not in the primary 10-K document), 33 remain. Snapshot 0 = each company's second-latest 10-K, snapshot 1 = latest. One source document per 10-K Item (sections found from "Item N" headings in prose or layout-table rows; table-of-contents rows ignored); 86k passages per snapshot. Table rows carry a deterministic context prefix (company, fiscal year, nearest heading). Topics = 8 metrics in the `finance` Domain; no constraints. Gold: blocks with the filer's inline-XBRL tag for the company-wide, full-period value agreeing with the company-facts API; 228 available company x metric slots (gold in both snapshots), median 2 gold passages per slot, mostly Item 8.
- Sequences (`bench/deltabench-edgar-v1/sequences.jsonl`, committed): 200 sequences / 1,007 turns, seed 11, dev/test split by company (alternating in sorted ticker order). Revocations remove one 10-K section holding gold for the current question; source updates switch to the latest 10-K.
- Recall is per slot: a company x metric slot counts as recalled if any of its gold passages is in the valid evidence; slots whose every gold copy is revoked are not counted. On the synthetic benchmark (one passage per slot) this equals the old passage recall; verified turn for turn (2,250 rows identical).
- Dev-only work before this note: a 5-sequence smoke run (dejarag 90 retrieval ops / full 140 / exact_versioned 86; stale turns 0 / 0 / 5; slot recall 0.33 for all), and a retrieval diagnostic on the 115 dev slots: best gold rank within the company, BM25 hit@5 0.50, @10 0.66, @20 0.82; hashing dense hit@5 0.31. Statement-name queries were tried and rejected (BM25 hit@5 0.43). No other tuning.
- **Pre-registered run:** test split (100 sequences), planner C (library default), cold start, 3 trials, all systems. Report: stale-turn rate per system; retrieval ops of dejarag relative to full and to exact_versioned with bootstrap 95% intervals; slot recall per system. Go/no-go is unchanged: does dejarag use fewer retrieval ops than exact_versioned at equal recall? Expectation stated in advance: no cost win (no sufficiency effect without constraints; revocation handling costs ops), with a safety gap like the synthetic one.
- Secondary, same split: the context-prefix ablation (world built with `--no-context`), dejarag and full only, 1 trial; report slot recall with and without the prefix.
- Known limitation stated in advance: absolute recall is bounded by the retrievers (BM25 + a hashing stand-in for dense, no semantic model), equally for every system; it is not a reuse effect.

**Phase 16: real embedder (bge-m3), plumbing + pre-registration (written before any bge-m3 result)**
- `OllamaEmbedder` (llm/ollama.py, `/api/embed`, digest-pinned `model_version`, batches of 64 with 4 in flight: measured 48.6 passages/s vs 11.5 at 32 x 1 on an RTX 3050 6GB), `CachedEmbedder` (operators/embedding.py; SQLite keyed by model_version + sha256(text); vectors stored as float32 and re-read, so a fresh embedding equals every later hit and rebuilds are identical). numpy added as a dependency for dense search.
- `DenseIndex` now holds one L2-normalized float32 matrix (88M Python floats per snapshot would not fit) and scores in float64, rounded to 1e-9 so ties do not depend on BLAS summation order; built in batches with a per-batch timeout. `SEARCH_VERSION` -> exact-cosine-v2. `PassageSet.candidates` uses a per-entity index (same passages, same order). Synthetic oracle (planner C, test, 3 systems) re-verified identical turn for turn (2,250 rows).
- Pre-registered evaluation of bge-m3 on DeltaBench-EDGAR: (1) dev diagnostic as in Phase 15 (best gold rank per dev slot, hit@k for dense), reported whatever it shows, no tuning on it; (2) test split, planner C, all systems, 1 trial (ops and recall are deterministic; latency comes from the 3-trial hashing run), embedder bge-m3. Report slot recall per system next to the hashing run, and the same safety/cost metrics. Hypothesis: recall rises for every system alike, and the reuse comparisons (stale rate, ops vs full and vs exact_versioned) stay as in the hashing run, since reuse does not depend on retrieval quality.
- Dev diagnostic result (pre-registered step 1; 115 dev slots, snapshot 1): bge-m3 dense hit@3 0.13, @5 0.26, @10 0.53, @20 0.78, @50 0.90 (hashing: 0.22 / 0.31 / 0.47 / 0.69 / 0.82; BM25: 0.32 / 0.50 / 0.66 / 0.82 / 0.90). bge-m3 helps at depth but not at the top-5 the planner uses. Reading: a 10-K has many rows that mean the same thing (segment, prior-year, quarterly revenue); semantic similarity ranks them alike, while gold is one specific consolidated current-period row. The lever for this data is depth plus a precise final stage (more candidates, then a reranker or a period check), not a better embedder. Not acted on here; the test run proceeds as registered.

**Phase 15 results (DeltaBench-EDGAR, test split, per the pre-registration)**
- Main run `report-edgar-20261201T050757Z-3ee9cd.md` (100 sequences, 507 turns, 3 trials, planner C, hashing dense):
  - Safety: dejarag stale-turn rate **0.000**; exact_versioned 0.241 (1.22 stale turns per sequence [1.01, 1.43]), exact_naive 0.464, semantic@0.95 0.310, abl_no_versions 0.270. All three exact/semantic caches serve the revoked section on 100% of revocation turns; the version-unaware ones serve last year's 10-K on 100% of source-update turns.
  - Cost: dejarag / full = 0.593x retrieval ops [0.568, 0.620]; dejarag / exact_versioned = **1.119x** [1.100, 1.138] (synthetic: 1.09x). Go/no-go: no cost win over exact operator caching on real data either, as expected in advance. The gap is again revocation handling (exact_versioned runs 0 ops on revocation turns and serves the revoked text; dejarag re-runs 2.36 ops).
  - Evidence sufficiency has no effect here (no constraints): dejarag / dq_no_sufficiency = 1.000.
  - Slot recall 0.435 for every correct system; caches that serve stale text lose recall on top (exact_naive 0.335, semantic 0.360), because stale passages do not count.
- Context-prefix ablation `report-edgar-20261201T070226Z-7a68a7.md` (dejarag + full, 1 trial, world built with `--no-context`): slot recall **0.541 without the prefix vs 0.435 with it**; ops and stale rate unchanged (3.16 / 5.32 ops per turn, 0 stale). The prefix, a design choice made before any data, hurts: it adds the same company/year/heading words to every row of a filing, which dilutes what distinguishes a row for both BM25 and the embedding. Latencies of the two runs are not comparable (the ablation ran after the dense/candidate speedups).
- Reading: the safety result reproduces on real filings and real document changes; the cost result (no win over exact caching) also reproduces. Absolute recall is limited by retrieval (dev diagnostics: gold rows rank just below top-5), which is shared by all systems.

**Phase 16 results (bge-m3 on the EDGAR test split, per the pre-registration)**
- `report-edgar-20261201T070455Z-118e8a.md` (1 trial, planner C, context-prefix world): slot recall **0.451** for every correct system (hashing: 0.435); retrieval ops identical (dejarag 3.16 / full 5.32 / exact_versioned 2.82 per turn; ratios 0.593x and 1.119x as before); stale-turn rates unchanged (dejarag 0, exact_versioned 0.237, exact_naive 0.460, semantic 0.333). Hypothesis confirmed: a better embedder moves recall a little and all systems alike; the reuse results do not depend on the retriever. Single-trial latency is noisy (one outlier turn makes the abl_dq_keys latency ratio meaningless); use the 3-trial hashing run for latency.
- Overall retrieval reading after Phases 15-16: dropping the context prefix (+0.106) helped more than a semantic embedder (+0.016). Next lever (not yet run): retrieve deeper and add a precise final stage (fiscal-period check or reranker), on the no-prefix world, pre-registered on dev first.

**Phase 17 pre-registration (written before any run): deeper retrieval + a row-label rerank on EDGAR**
- World: the no-prefix build (`data/edgar/bench-v1-nocontext`, recall 0.541 in Phase 15), embedder bge-m3 (cached). Planner C is the control.
- Diagnosis behind it (Phases 15-16): the gold row is usually a statement row ranked just below the top 5 among rows that mean the same thing (segment, prior-year, quarterly). Two levers: a deeper candidate pool, and a precise, deterministic final stage that prefers rows whose label (text before the first " | ") is the metric's own line item.
- Candidates (all keep the planner's DAG shape; reuse logic untouched):
  - R0 = planner C (candidates_k 5, fused_k 5): control.
  - R1 = candidates_k 30, fused_k 5.
  - R2 = candidates_k 30, fused_k 10 (twice the evidence per slot: a depth/cost trade-off, reported, not eligible for selection).
  - R3 = R1 plus a `label_rerank` operator after fusion: fuse to 30, then order by (row label matches the topic's label patterns, fused rank) and keep 5. Label patterns are per-topic regexes in the finance `Domain` (e.g. revenue: "Total net sales", "Revenues"; total assets: "Total assets"), written once from general accounting vocabulary before the dev run, not edited after it.
- Selection rule: maximize dejarag slot recall on **dev** (1 trial; recall is deterministic) among R0, R1, R3 (equal evidence budget of 5 per slot); ties within 0.005 go to the simpler variant (R0 < R1 < R3). Report the chosen variant on **test** with dejarag, full and exact_versioned (stale rate, ops, recall), plus R2 on test as the depth trade-off.
- Cloud planner behaviour must not change: topics without label patterns get no rerank node (verified by re-running the synthetic turn-for-turn check).
- Dev selection (dejarag, 1 trial, no-prefix world, bge-m3; 3.00 retrieval ops per turn and 0 stale turns in every variant): R0 0.614, R1 0.679, **R3 0.757**, R2 0.726 (not eligible). Rule selects **R3** (margin 0.078 over R1). R3 also beats R2, which keeps twice the evidence per slot. Reports: report-edgar-20261201T085027Z-f6a81a (R0), T085315Z-d4bd54 (R1), T085600Z-65fa81 (R3), T085902Z-c601d6 (R2). Label patterns unchanged since the pre-registration.
- **Test results** (1 trial, no-prefix world, bge-m3; reports report-edgar-20261201T090222Z-f4acc0 (R3), T090739Z-1d768f (R0), T091251Z-3cebcc (R2)): slot recall **R0 0.609 -> R3 0.822** (+0.213) at the same evidence budget (5 passages per slot) and the same retrieval ops (3.16 per turn for dejarag); R2 (10 per slot) 0.832, i.e. the rerank recovers almost all of what doubling the evidence would, at half the evidence. Reuse results unchanged under R3: dejarag 0 stale turns, exact_versioned 0.231 at equal recall; ops ratios 0.593x full and 1.119x exact_versioned, as in every EDGAR run. Latency rises with depth (dejarag p50 49 -> 63 ms; single trial).
- Cumulative retrieval story on real filings (test slot recall): context prefix + hashing 0.435 -> bge-m3 0.451 -> no prefix 0.609 (bge-m3) -> deeper pool + row-label rerank **0.822**. Caveats: the label patterns encode accounting vocabulary for 8 metrics (domain knowledge, not learned); one sequence seed; single trial (recall and ops are deterministic).
- Library default unchanged (planner C, no rerank); R3 is selected with `--planner R3` for EDGAR. Making rerank the default for domains with label patterns is a separate decision.
- Update: the row-label rerank is now the library default (`PlannerConfig.rerank_pool = 30`; retrievers use max(candidates_k, rerank_pool) only for topics with label patterns). Topics without patterns, i.e. the whole cloud domain, plan exactly as before (test: default == variant C for cloud, default == R3 for finance). All named variants pin `rerank_pool`, so past runs reproduce. The SDK registers the operator.

**Phase 18 pre-registration (written before the test run): end-to-end on DeltaBench-EDGAR**
- Pipeline: typed message -> qwen3.5:4b intent compiler with grounding (company aliases, e.g. "Apple" for aapl; tickers never matched in text) -> library-default planner (row-label rerank on) over the no-prefix world with bge-m3 -> qwen3.5:4b cited answer (every sentence must cite verified spans, else abstain). Sequences now use company names in messages (regenerated; intents and events byte-identical to the committed ones).
- Fixes found by a 2-sequence dev smoke run (no measurement taken from it): the finance domain has no constraint attributes and its JSON schema carried an empty enum, which Ollama rejects (HTTP 400); the schema now admits no constraints for such domains (cloud schema byte-identical, test added).
- Run: first 20 test-split sequences, one run, temperature 0. Report per revision kind and overall: intent exact / plan-equivalent match; fact recall = share of (company, metric) slots whose answer states the figure as displayed in the filing (commas optional; strict: "$416.2 billion" does not count); citation precision = share of citations pointing at a gold (XBRL-tagged) passage (strict: a correct figure cited from an untagged copy counts as imprecise); abstain rate; time per turn.
- No expectations on fact recall are stated beyond: it is bounded above by retrieval slot recall (~0.82 under this planner) and by the strict string match.

**Phase 18 results (end-to-end on DeltaBench-EDGAR, per the pre-registration)**
- `report-edgar-e2e-20261201T101440Z-216398.md`: 20 test sequences, 99 turns, qwen3.5:4b, bge-m3, default planner. Compiler: **99/99 intent exact match** (aliases + grounding; neutral re-asks skip the model). Fact recall 0.612 (new questions 0.750, unrelated 0.846, add_entity 0.354, revoke 0.431); citation precision 0.371 (strict: gold = XBRL-tagged copies only); abstain 0.000. Median per turn: compile 3.45 s, retrieval 0.07 s, generation 9.44 s.
- Diagnostic (not a measurement; first 3 test sequences re-run with answer text logged, `e2e-20261201T104102Z-204c5f`): the fact-recall metric is **lenient in one important way**: the model often lists every column of a statement row ("200,966, 164,501 and 134,902"), which contains the gold figure without identifying the current year, and counts as a hit. So 0.612 means "the gold figure appears in the answer", not "the answer identified it". Real errors seen: figures from a neighbouring line or year (Alphabet cash 24,048 vs 23,466; Amazon long-term debt 52,623 vs 65,648), retrieval returning segment rows instead of the consolidated total (Honeywell revenue), and after revocations the remaining copies of a figure not retrieved. Cosmetic: the answer prompt renders entity ids, so answers say "Hon" for Honeywell.
- Reading: the compiler and the reuse machinery are not the bottleneck on real data (100% plan match, retrieval 0.07 s/turn); answer correctness is. Next steps if pursued: structured answers (one value per company x metric x fiscal year, cited) so grading can be exact and the year explicit; render aliases in the answer question; deeper retrieval after revocations.
- The e2e log now records answer text and per-slot hits (`answer`, `fact_hits`) for later analysis.

**Phase 19 pre-registration (written before the test runs): structured, validated fact answers**
- Motivation (Phase 18): free-text answers list every year's column, so "gold figure appears in the answer" (0.612) does not show the answer identified the figure; answer correctness is the bottleneck.
- `FactAnswerGenerator` (runtime/answer.py, prompt facts-v1): the model returns `{entity, metric, value, passage}` per pair, under a schema whose enums are the intent's entities and metrics, asked for "the most recent fiscal year shown, copied exactly". A deterministic validator keeps a value only if it occurs as a whole number in the cited passage's verified text, one value per pair, pair within the intent; everything else is dropped and counted; a turn with no valid value abstains. The model never decides support. Session now passes the intent and company display names (first alias) to the generator, and the answer question renders names instead of ids.
- Runs: the same first 20 test sequences as Phase 18, qwen3.5:4b, bge-m3, default planner, one run each: (a) `--answers facts`, (b) `--answers sentences` re-run (the question now shows names, so Phase 18's 0.612 is no longer a like-for-like baseline).
- Primary metric (facts mode): **exact slot accuracy** = share of (company, metric) slots whose stated value equals a displayed gold figure (commas ignored); also answered rate (a validated value stated at all) and the lenient Phase 18 metric for both modes. Citation precision as before (strict, tagged copies only).
- No expectation beyond: exact accuracy <= answered rate <= retrieval slot recall (~0.82).

**Phase 19 results (per the pre-registration)**
- Facts mode `report-edgar-e2e-20261201T112656Z-e22747.md` (20 test sequences, 99 turns): compiler 99/99; **exact slot accuracy 0.424**; answered (a validated value stated) 0.849; lenient metric 0.424; citation precision 0.458; abstain 0.01; median generation 4.6 s/turn. By kind: new 0.55, unrelated 0.65, add_entity 0.23, replace_entity 0.31, revoke 0.33, source_update 0.40.
- Sentences mode re-run with names `report-edgar-e2e-20261201T114045Z-2e23d4.md`: lenient 0.599 (Phase 18 with ids: 0.612), citation precision 0.413, generation 8.4 s/turn.
- Reading: the lenient free-text metric overstated answer quality by ~0.18; exact accuracy with structured answers is 0.42. The validator guarantees every stated number exists in its cited passage, but not that it is the right number. Breakdown over 272 slots: correct 38.6%; a valid number from another row or passage (segment, other table) 24.6%; nothing valid stated 22.1%; right row but another year's column 14.7%.
- Next levers, in order of size: (1) wrong row: retrieval/rerank hands the answerer segment rows among the 5 per slot (the rerank orders but does not exclude); (2) unanswered: ~18% of slots have no gold passage retrieved at all (retrieval recall 0.82); (3) wrong year: table rows reach the answerer without their column headers; attaching the table's header row (years) to the text shown to the answerer, not to the indexed text (Phase 15 showed indexed prefixes hurt retrieval), should remove most of it.

**Corrections (2026-12-02, before any Phase 20 run)**
- Phase 19's reading was wrong about "nothing stated" (22.1%): it was attributed to retrieval without checking. `FactAnswerGenerator`/`AnswerGenerator` cap evidence at 12 passages while the planner supplies 5 per slot. From the Phase 19 log: answered rate 0.969 at 2 slots (64 turns), 0.833 at 3 (4), 0.639 at 4 (27), 0.375 at 6 (4); exact 0.500 / 0.250 / 0.296 / 0.250. Consistent with truncation, not proof of it (larger questions may also be harder). Phase 18 has the same defect. The 0.82 retrieval recall is over 100 sequences, not these 20, so "18% not retrieved" was also not established for them.
- The context prefix was dropped because of the Phase 15 ablation, which ran on the **test** split. All later test numbers on the no-prefix world (Phases 17-19, incl. 0.609 and 0.822) therefore carry a selection made on test. The R0-R3 choice itself was made on dev. Published text saying every fix was chosen on dev has been corrected.
- The 42% (mean of per-turn accuracy) and 38.6% (pooled over slots) are the same data under two averages.
- Test sequences 1-20 have been read for error analysis (Phases 18-19) and are development data from here on.

**Phase 20 pre-registration (written before any run)**
- Check 0 (late dev check of the prefix choice): dev split, planner C, bge-m3, dejarag, context world vs the no-prefix dev value already measured (0.614). Reported either way.
- Factors, all deterministic: T = evidence cap raised from 12 to 40; A = each table row's column-header row shown to the answerer only (never indexed; values validated against passage text alone); B = rerank keeps only label-matching rows when any match (planner R3X).
- Dev: first 20 dev sequences, facts mode, qwen3.5:4b, bge-m3, no-prefix world, one run each: F0 (none), T, T+A, T+B, T+A+B. Select the highest exact slot accuracy pooled over slots; within 0.01 prefer fewer factors.
- Test: test sequences **21-40** (not previously run end to end or read), F0 and the selected variant. Same 17 or so test companies as before, so not new companies. Report exact (pooled and per-turn), answered, by slot count.
- Amendment (before any run): qwen3.5:4b's server context is 4,096 tokens and Ollama rejects longer prompts with an error, so T could fail as an abstention. `num_ctx` 16384 is set for all five variants including F0.

**Phase 20 dev results (selection recorded before any test run)**
- Check 0: dev recall 0.366 with the context prefix vs 0.614 without (planner C). Dev would also have chosen no prefix; this is after the fact and does not make the earlier test numbers held out.
- 102 turns, 283 slots, one run each; exact / answered pooled over slots (per-turn exact): F0 0.452 / 0.820 (0.484); T 0.530 / 0.883 (0.539); **T+A 0.615 / 0.852 (0.622)**; T+B 0.505 / 0.905 (0.527); T+A+B 0.569 / 0.876 (0.578). No intervals.
- By slot count, F0 -> T exact: 2 slots 0.56 -> 0.56, 3 0.44 -> 0.59, 4 0.34 -> 0.48, 6 0.44 -> 0.56. The cap cost accuracy only where it could truncate (5 passages per slot, cap 12). Exclusive label rows (B) lowered accuracy in both comparisons.
- Selected by the registered rule: **T+A** (`--planner R3 --max-evidence 40 --headers`). Test runs: F0 and T+A, sequences 21-40, `--num-ctx 16384`.

**Phase 20 test results (sequences 21-40, one run each, 107 turns, 323 slots, 20 sequences)**
- Exact pooled (per-turn) / answered: F0 0.372 (0.425) / 0.731; **T+A 0.635 (0.656) / 0.879**. Compiler 107/107 in both. Abstentions 2 vs 1.
- By slots per turn, exact F0 -> T+A (slots): 2 0.518 -> 0.684 (114); 3 0.476 -> 0.667 (42); 4 0.278 -> 0.630 (108); 6 0.238 -> 0.595 (42); 8 0.000 -> 0.250 (8, one turn); 9 0.111 -> 0.444 (9, one turn).
- Difference 0.263; paired bootstrap over sequences 95% interval [0.204, 0.318]; better on 19 of 20 sequences, worse on 1. The interval was not pre-registered (added after seeing the point estimate); it covers sequence sampling only, not model-run variation.
- T alone was not run on test, so the split between cap and headers is known on dev only.
- Scope: new questions, same test companies; the no-prefix corpus choice was made on test (see Corrections); 8 metrics. Stated but wrong: 0.244 of slots; not stated: 0.121. Test errors were not read.
- Defaults unchanged (`max_evidence=12`, no headers): the raised cap needs a larger model context (Ollama rejects overlong prompts). Sequences 21-40 remain unread.

**Phase 21: evidence truncation is visible; EDGAR e2e defaults (2026-12-03)**
- `Answer.evidence_dropped` counts evidence the model never saw, on answers and abstentions, through the API, the trace UI, e2e rows and reports. Reports also state the cap, headers and num_ctx; rows keep the abstention reason.
- `e2e --bench edgar` now defaults to the Phase 20 selection: facts, no-prefix world, 40 passages, headers, num_ctx 16384. The Phase 18-20 commands need explicit flags to be reproduced (`--max-evidence 12 --no-headers`, `--num-ctx 4096` before Phase 20).
- Asking for headers from a world without them, or with free-text answers, is now an error instead of silently doing nothing.
- Library default cap stays 12: a larger one needs a matching model context.

**Phase 22 pre-registration: permission-aware cache baselines (2026-12-04, before any run)**
- Why: every cache DejaRAG was compared with ignores permissions, so "0 vs 24-46% bad turns" does not show that its mechanism is needed. Three simple permission-aware caches, all = exact_versioned plus one rule: `exact_scope` (whole-scope policy version in the key), `exact_postfilter` (drop revoked evidence from hits), `exact_provenance` (reject a hit whose own evidence contains a revoked source, or that was computed while a now-readable source was hidden).
- Runs: EDGAR test split, planner R3, bge-m3, no-prefix world, 1 trial (ops, recall and output are deterministic), cold and warm; synthetic test split, planner C, 1 trial, cold. Systems: dejarag, full, exact_versioned, the three above.
- Report: stale-turn rate; retrieval ops per turn and ratio dejarag / each safe baseline with bootstrap intervals over sequences; slot recall; share of turns whose ordered output equals full re-execution (new `output_key` in the log).
- Prediction (by argument, not data): exact_scope safe and more expensive than dejarag; exact_postfilter safe, cheapest, but output differs from full after revocations; exact_provenance safe, output equal to full, and **no more ops than dejarag**, because a revoked source inside a step's result is always inside its eligible set but not conversely.
- Consequence fixed in advance: if exact_provenance is safe, output-identical and costs the same or less, precise invalidation as built is **not** a contribution, and no paper claim may rest on it. Adopting the rule in DejaRAG would then be a separate, later change.
- Benchmark bias to report: each sequence has at most one revocation, aimed at a section holding gold for the current question; no restorations inside a sequence.

**Phase 22 results (test splits, 1 trial; reports 20261203T190217Z-5785d9 synth cold, 190354Z-3e6a39 EDGAR cold, 190804Z-ac4575 EDGAR warm)**
- All three permission-aware caches: 0 stale turns in every run. "0 vs 24-46%" holds only against caches that ignore permissions.
- Retrieval ops/turn, synth cold | EDGAR cold | EDGAR warm: dejarag 3.096 | 3.156 | 1.191; exact_provenance 3.079 | 3.156 | 1.886; exact_scope 3.363 | 3.531 | 2.118; exact_postfilter 2.861 | 2.821 | 0.809; full 5.563 | 5.321 | 5.321.
- dejarag / exact_provenance: 1.006 [1.002, 1.010] | 1.000 | 0.632 [0.568, 0.691]. Output equal to full on every turn for dejarag, exact_provenance and exact_scope. exact_postfilter differs from full on 149/750, 104/507 and 153/507 turns (recall unchanged cold; 0.783 vs 0.822 warm).
- Prediction: right cold (synth slightly cheaper, EDGAR identical), **wrong warm**. Cause by reading the rule, not measured: exact_provenance keeps one entry per key and rejects it if *any* source hidden at compute time is readable now, even one outside the step's domain; warm runs restore access between sequences, so this triggers often. dejarag keeps one artifact per relevant revocation set.
- This is not evidence that dejarag beats a good provenance cache: keeping several entries and checking only hidden sources inside the domain accepts every hit dejarag accepts (same relevant revocations, own evidence readable), so it can need no more executions at equal cache contents. Not built or run.
- Consequence applied: cold, precise invalidation is not a contribution. Warm sharing across different permission sets is where the rules differ; warm runs here are an artifact of per-sequence policies, not a user model.
- Related-work first pass (not a full review): FinCacheServe (arXiv 2607.26076) does version-checked answer caching on SEC filings; SemanticALLI (2601.16286) and SemReuse (2610.16035) do stage-level and partial reuse; permission-aware RAG cache prototypes exist. No work found combining partial reuse on revised questions with both document and permission changes.

**Phase 23: BM25 score leak, fix and pre-registered reruns (2026-12-04, before any rerun)**
- Flaw: BM25 document frequencies and average length were corpus-wide, so the scores and order of visible passages depended on the words of passages in other scopes and of revoked sources. Reproduced: five hidden documents containing one of two query words decide which of two visible passages ranks first. No hidden text was ever returned. Known problem (Buettcher & Clarke, FAST 2005); prime directive 3 (fail closed on access control) was not met for side effects on ranking.
- Fix: statistics over the step's own candidates (scope, not revoked, entity filter), operator version 2 and a stats version in the index version, so old artifacts cannot be reused. Dense scores do not depend on other passages (tested). `access_dependencies` is unchanged and still exact, now because every in-domain revocation can change the statistics.
- Fixture: `tests/test_score_leakage.py` (other scope and revoked; with and without entity filter; scores and order).
- Not covered: timing, cache-hit side channels, and snapshot/index version hashes in traces, which change when hidden documents change.
- Reruns: test splits, 1 trial. Synthetic cold (planner C) and EDGAR cold (R3, bge-m3, no-prefix), all systems; EDGAR warm with the six Phase 22 systems; EDGAR e2e sequences 21-40 with the Phase 20 selection (T+A).
- Predictions: dejarag stays at 0 stale and output equal to full; its ops change little; **exact_provenance and exact_postfilter stop matching full after some revocations** (a revoked source outside the result now changes other scores), which reverses the cold conclusion of Phase 22 for exactness, not for staleness. Recall may move either way; the statistics choice will not be tuned on these runs.
- All earlier results used the leaking scores and stay labelled as such.

**Phase 23 results (after the BM25 fix; test splits, 1 trial; reports 20261203T192057Z-43ce56 synth cold, 192322Z-77e256 EDGAR cold, 194039Z-10c2b5 EDGAR warm, e2e 194332Z-554b24)**
- dejarag: 0 stale turns and ordered output equal to full on every turn in all three runs. Ops unchanged to three decimals: 3.096 | 3.156 | 1.191. EDGAR cold ratios: full 0.593 [0.568, 0.620], exact_versioned 1.119 [1.100, 1.138], exact_scope 0.894 [0.878, 0.910], exact_provenance 1.000.
- EDGAR slot recall 0.8219 -> 0.8232. e2e T+A exact 0.635 -> 0.644 (205 -> 208 of 323; difference interval [-0.040, 0.062]; 4 sequences better, 6 worse, 10 same), answered 0.879 -> 0.892. One turn exceeded the 40-passage cap (5 items). Sequences 21-40 have now been run three times; not tuned on.
- **Prediction wrong**: exact_provenance still equals full on 750/750, 507/507 and 507/507. exact_postfilter differs on 149, 101 and 151 turns as before. Likely reason: each sequence has at most one revocation, of a section holding gold. The gap exists (counterexample in `tests/test_score_leakage.py`) but this benchmark does not expose it. `output_key` compares passages and order, not scores.
- Conclusion: the domain rule is exact by construction at the same cost as provenance cold; no measured advantage. dejarag's warm advantage (0.632x) stands with the Phase 22 caveats.

**Paper idea, parked (2026-12-04)**: share ranked hybrid results across users with different permissions, exactly and without score leaks. Tension: shared BM25 statistics allow reuse but leak; visible-only statistics do not leak but limit reuse; dense scores avoid the conflict. Literature, first pass: visible-only statistics are a known mitigation (Espiritu & Cash, USENIX Security 2026); cross-user reuse by lineage exists (arXiv 2610.07258, 2505.18279, 2608.10509) but, in the parts read, none claims equality with a fresh run; over-fetched top-k views (Yi et al., ICDE 2003); secure XML cache (Feng et al., JCST 2008, abstract only). Pass rule set in advance: >= 25% fewer searches than the best exact baseline (including step-level same-access caches) at two or more realistic overlap levels, no leaks, output equal to fresh. Not run.

**Phase 24 pre-registration: sharing search steps across users with different permissions (2026-12-04, before any code or run)**
- Question: can users with different permissions share search work *exactly* (each gets what a fresh search under their own permissions returns), and does step-level sharing with certificates beat the best exact baseline by enough to justify a paper?
- Permission model (simulated; this benchmark has no real ACLs): 20 users in 4 groups of 5. Each source (one 10-K section) is restricted with probability r and then visible to exactly one random group; unrestricted sources are visible to everyone. A user's hidden set = restricted sources of other groups. Levels r = 0.1 and 0.3 (called realistic here) and 0.5 (stress). Three permission seeds per level.
- Workload: EDGAR test split, 100 sequences in order, sequence i asked by user i mod 20, one cache shared by all. Source updates (snapshot events) apply as usual; revocation events are ignored (permissions are the per-user hidden sets). Planner R3, bge-m3, no-prefix world. Hidden sources are excluded at retrieval for that user.
- Systems, all on the same plans: `full` (no cache, the reference); `per_user` (exact step cache, one per user); `same_vis` (the best exact baseline: one shared step cache keyed on input contents, versions and the user's hidden sources inside the step's domain); `cert` (`same_vis`, plus for dense steps a shared top-K' list over the step's whole domain, K' = 2k; a user's result is that list minus their hidden sources, cut to k, used only if at least k remain or the list covered the whole domain; otherwise as `same_vis`). BM25 steps get no certificate: with visible-only statistics their scores differ between users.
- Exactness argument for `cert` dense steps: a passage's dense score does not depend on other passages, so the top k of the visible candidates are the first k visible items of any longer ranking of the full domain.
- Metrics: retrieval operations (BM25 and dense executions, including certificate builds); exact-output rate per system against `full`, per turn (ordered final evidence).
- **Pass rule (fixed now):** `cert` is exact on every turn, and needs >= 25% fewer retrieval operations than `same_vis` (mean over the three seeds) at **both** r = 0.1 and r = 0.3. Otherwise the sharing idea is dropped, and any write-up is a benchmark/negative-result report.
- Expectation by argument: the saving is capped near the dense share of operations (about half), and is largest when users see different things; `same_vis` already shares everything between users who see the same documents in a step's domain.
- Known limits: simulated permissions; one domain; dense-only certificates; timing and cache-hit side channels not addressed (computing over hidden passages is invisible in results by the equality check, not in timing).

**Phase 24 results (2026-12-04, run 20261204T163304Z, `results/deltabench/sharing.jsonl`): FAIL**
- Exactness held: `per_user`, `same_vis` and `cert` matched `full` on 507/507 turns in all 9 runs.
- Retrieval operations per turn, mean of 3 seeds (`full` 5.321 and `per_user` 2.627 in every run):

  | r | same_vis | cert | cert saving vs same_vis (per seed) |
  |---|---:|---:|---|
  | 0.1 | 1.479 | 1.252 | 15.3% (17.4, 10.7, 18.0) |
  | 0.3 | 1.801 | 1.556 | 13.6% (11.3, 7.3, 22.4) |
  | 0.5 (stress) | 1.870 | 1.732 | 7.4% (5.5, 11.4, 5.2) |

- Verdict: below the 25% bar at both realistic levels, so the sharing idea is dropped as a paper claim. Cause: after removing a user's hidden sources, the top-2k list often had fewer than k visible items (falls back to search; 23-222 of attempts per run, growing with r). A larger K' was not tried; choosing it now would be tuning on these results.
- Exploratory, not pre-registered: `same_vis` (DejaRAG's step keys with per-step hidden sets) needed 43.7% / 31.4% / 28.8% fewer operations than `per_user` at r = 0.1 / 0.3 / 0.5. Not compared with a cache shared per identical-access group (the obvious stronger baseline), so not a claim.
- Any write-up is a benchmark and negative-result report.

**Phase 25: SEC demo app and a bring-your-own-retriever layer (2026-12-08; engineering, no new measurement)**
- `python -m dejarag.demo` (`dejarag/demo/edgar.py`): the API over both 10-K snapshots of six companies, Phase 20 answer setup (facts, 40 passages, headers, qwen3.5:4b, bge-m3). Admin actions as principal `admin`: revoke/restore a section, switch snapshot. Principals: `analyst` (granted), `intern` (refused). One lock orders turns and admin actions, so a switch never lands mid-turn (conservative; it serializes requests). Placeholder authentication as before; local only.
- Per turn, the demo also runs the same plan through an exact versioned cache that ignores permissions (`run_plan_cached`, its own cache) and reports its searches, revoked sections it would cite, and whether its evidence equals DejaRAG's. Display only: it never feeds answers, the store or reuse.
- API refactor: `create_app` takes a `Backend` protocol (policy, store, `session()`, `resolver()`) instead of `sdk.Runtime`; `Runtime.resolver()` added. No behaviour change for the plain API.
- `ExternalRetriever` (`operators/external.py`) + `IncrementalSearch` (`incremental.py`): wrap any async search function; per query one step per retriever, RRF when several, merge. Contract: deterministic per `data_version`, bump it on any index change, filter excluded sources before ranking. Violations fail closed (`RetrieverContractError`; executor leak check; store `DeterminismViolation`). Default `access_dependencies` = every revocation in the scope (black box); an optional `domain` narrows it and is exact only for engines whose scores do not depend on other visible documents.
- Found while testing: a `domain` that under-approximates (claims a query can only return one provider's documents when the engine returns others) keeps the old signature after a revocation; the validator refuses the cached result (it cites the revoked source) and the rerun's different content under the same signature raises `DeterminismViolation`. Loud failure, not a stale answer; kept as a test. It is caught only when the revoked source was in the cached result; with independent scores, a revoked source outside the result cannot change it.
- Live check (not a benchmark): Apple+Microsoft -> swap to Alphabet ran 4/8 searches; repeat 0; revoking Apple Item 8 ran 4 while the exact cache ran 0 and cited the revoked section; the newer filing reran 8/8; intern refused.
- Tests: `tests/test_demo.py` (3), `tests/test_incremental.py` (9). 196 offline tests.

**Phase 26: library v0.1 packaging (2026-12-20; engineering, no new measurement)**
- Goal: ship the bring-your-own-retriever layer as `pip install dejarag`. The planner, LLM compiler, demo and benchmark stay in the repo as research code; the product surface is `IncrementalSearch` + `ExternalRetriever` + an access policy.
- `AccessControl` protocol (`can_read`, `revoked_sources`) replaces the concrete `AccessPolicy` type in the executor and `IncrementalSearch`. `AccessPolicy` still satisfies it.
- The executor now reads `revoked_sources` once per scope per request and derives the access fingerprint from that same set (same formula as `AccessPolicy.version`, so signatures are unchanged). Before, it called `version()` and `revoked_sources()` separately; with an external policy those two calls could disagree mid-request.
- `CallbackPolicy` adapts an app's own authorization: `can_read` grants only on exactly `True` (other values or exceptions deny); `revoked_sources` errors or malformed results raise `PolicyUnavailable` (a subclass of `AccessDenied`) before any search or reuse. Scope remains the unit of access: per-user document ACLs map to one scope per permission group. Per-principal visibility within a scope is not supported (Phase 24 showed sharing across such users does not pay off).
- Store: `passage_text` table (content hash -> text, hash checked on insert, immutable, orphans deleted on eviction) so results reused after a restart still have text. The cache file therefore holds document text. `IncrementalSearch(store=path)` opens a file store; `max_cached_per_scope` evicts LRU after each search.
- Sync search functions run via `asyncio.to_thread` (a timed-out call keeps running in its thread; its result is discarded). Results must be a sequence of `Hit` or it is a contract error. `search_sync` / `close_sync` / context managers; `search_sync` refuses inside a running loop.
- Packaging: fastapi/uvicorn moved to the `server` extra (core import verified not to load them); MIT licence; `py.typed`; sdist is an explicit allow-list after a first build picked up untracked local files. Nothing was published.
- Tests: `tests/test_library.py` (15, counting parametrized cases). 212 offline tests.

**Phase 27: framework adapters, 0.2.0 (2026-12-21; engineering, no new measurement)**
- `dejarag/integrations/{langchain,llamaindex}.py`, optional extras `[langchain]`, `[llamaindex]`; the core import is tested not to load them. Both directions: a vector store/index -> `ExternalRetriever`, and `IncrementalSearch` -> the framework's retriever (`DejaRAGRetriever`, `DejaRAGLlamaRetriever`, with an optional `split` into subqueries).
- Exclusion happens inside the store's search: LangChain via a user-supplied `filter_for(request)` (helpers `nin_filter` for Mongo-style stores, `callable_filter` for predicate stores); LlamaIndex via a standard `MetadataFilters` NIN (stores without NIN raise). Revocations without a filter are refused (`RetrieverContractError`) rather than post-filtered. Optional `scope_key` (LlamaIndex) adds an EQ filter and a scope check on every returned node.
- `score` is a required argument for LangChain stores: found while testing that InMemoryVectorStore does not implement relevance scores, and that stores disagree on direction (distance vs similarity). `ExternalRetriever` sorts by score, so declaring the wrong kind silently reverses the ranking; a test pins this.
- Chroma example (`examples/chroma_example.py`) with real embeddings: chromadb 1.5.9's default embedding fails with tokenizers 1.0 (`enable_truncation` missing); works with tokenizers<1. The run shows the coarse revocation cost: withdrawing one document reran all 4 searches, 2 of which never returned it.
- Open (candidate next step): for engines whose scores do not depend on other documents (pure vector similarity), a revocation can only change results that contained the revoked source, so "rerun only if the revoked source is in the cached result" is exact there. Supporting it needs the store to accept a new artifact under a key whose old artifact was rejected (today that raises DeterminismViolation).
- README links are absolute GitHub URLs (PyPI renders the README). CI workflow `test.yml` (ruff, mypy --strict, pytest on 3.11 and 3.12). Adapters tested against the minimum versions declared (langchain-core 0.3.86, llama-index-core 0.12.52) from the built wheel.
- Tests: `tests/test_integrations.py` (11). 223 offline tests.

**Phase 28: reuse across revocations for independent-score engines (2026-12-21; engineering + synthetic check)**
- Opt-in `ExternalRetriever(scores_independent=True)` (also on both adapters), via `Operator.revocation_reuse`. Claim: a top-k result computed while A was revoked is the top-k of what is visible under B if A ⊆ B and none of its own sources are in B, provided each score depends only on (query, document), the order is deterministic and the search is exact. Restorations (A ⊄ B) recompute unless an earlier result with a smaller basis qualifies.
- Executor `_resolve_by_basis`: results are stored under their exact signature (full revoked set B) plus a `revocation_basis` row (family = signature without revocations, B). Lookup scans the family's candidates (exact basis first, then by signature); each must pass the basis check, a fingerprint consistency check and the normal validator against the *current* revoked set. Evidence provenance uses the family signature, so reused and fresh results are identical field for field (tested), and downstream merge reuses too. This resolves the Phase 27 open item without letting one signature hold two contents.
- Not valid for BM25 (collection statistics) or approximate indexes (HNSW: filtered traversal can return other neighbours). Counterexample test: a BM25-style engine wrongly flagged reuses a result that a fresh search ranks differently. Default stays coarse.
- Tests: `tests/test_revocation_reuse.py` (20, including 12 randomized 25-step sequences checked against fresh searches every step), plus one LangChain test. 244 offline tests.
- Synthetic measurement (scratch script, not a benchmark; 200 random 16-d vectors, 8 queries, 4 per turn, 30 turns, 20 seeds, random documents revoked, 10% restore chance): searches flagged vs coarse 0.199 (top-5, revocations on 30% of turns), 0.139 (top-5, 70%), 0.292 (top-20, 30%), 0.257 (top-20, 70%); 0 mismatches against fresh searches over 2,400 checked turns per setting. Random revocations mostly miss every result, so this overstates savings where revocations target relevant documents (as in DeltaBench-EDGAR). Not a claim until measured on a real benchmark.
- Known cost: the candidate list per family grows with each distinct revoked set that forced a run; lookups scan it. Eviction removes basis rows with their artifacts.

**Phase 29: repository cleanup (2026-12-21)**
- Removed from the repository: the Next.js trace UI (`web/`), the SEC demo backend (`dejarag/demo`, `tests/test_demo.py`) and the study notes (`notes/`). The library, adapters, HTTP API, benchmark harness, benchmark data, results, technical report and this log stay. A full copy of the earlier tree is kept offline.

**Phase 30 pre-registration: revocation-basis reuse for dense steps on DeltaBench-EDGAR (2026-12-21, before any run)**
- Change under test: `DenseOperator(revocation_reuse=True)`. A dense step's result is reused across revocations of sources it does not contain, with revoked sets restricted to the step's entity domain (so it reuses at least whenever the domain rule does). BM25 steps are unchanged (collection statistics make the claim false for them).
- Systems: `dq_dense_basis` (the change), `full_dense_basis` (same operators, no reuse), plus `dejarag`, `full`, `exact_provenance`, `exact_versioned` for reference. Setting identical to the Phase 23 EDGAR cold run: test split (100 sequences, 507 turns), planner R3, bge-m3, no-prefix world, empty cache per sequence, 1 trial (counts are deterministic).
- Hard requirements: `dq_dense_basis` has 0 stale turns and an `output_key` equal to `full` on 507/507 turns. Any failure is a bug, reported as such.
- Primary metric: retrieval ops per turn, ratio `dq_dense_basis` / `dejarag` with the bootstrap 95% interval over sequences.
- Prediction: a small saving at most. Each sequence has at most one revocation, and it targets a section that holds gold for a company in the question, so the dense step for that company usually contains the revoked section and reruns anyway. Savings can come only from dense steps whose top-k misses the revoked section (other metrics of the same company).
- Pass rule: claim a saving only if the interval's upper bound is below 1.0. Otherwise report "no measurable saving on this benchmark". Nothing is tuned after the run.

**Phase 30 results (2026-12-21; run 20261220T202825Z-3e67fe, report in `results/deltabench/`)**
- Hard requirements met: `dq_dense_basis` 0 stale turns; `output_key` equal to `full` on 507/507 turns (`full_dense_basis` also 507/507).
- Primary metric: retrieval ops identical to `dejarag` on every one of the 507 turns (1,600 vs 1,600; ratio 1.000, interval [1.000, 1.000]). Pass rule not met: **no measurable saving on this benchmark.**
- Why (as predicted): each revocation removes a section that holds gold for a company in the question, so the dense step for that company contains the section and reruns either way, and the other metrics of that company are retrieved by the same per-company steps. Revocation turns cost 2.36 ops for both systems.
- Decision: the dense flag stays in the code (off by default, tested exact). The library feature (`scores_independent=True`) keeps its README wording: it helps when withdrawn documents are often outside the cached results, which this benchmark does not exercise. The synthetic Phase 28 numbers remain uncorroborated by a real benchmark.

**Phase 31: patching results after document updates; shared file stores (2026-12-21; engineering + synthetic check)**
- Research basis: top-k results under independent scores can be maintained under insertions by searching only the new items and merging, as search engines do per index segment (Lucene collects top-k per segment and merges); deletions behave like revocations. Cache-invalidation work for RAG (dependency/reverse-index invalidation, e.g. FinCacheServe) invalidates on change; it does not patch.
- `ExternalRetriever.apply_update(new_version, changed_sources)`. With `scores_independent=True`, a cached result from an earlier version (up to 32 back) that contains none of the changed sources is patched: one search with `SearchRequest.only_sources = changed`, merged with the old top-k. Claim: every source visible now is either changed, or was visible then with the same score and ranked below the old result. Results that contain a changed source rerun in full. Setting `data_version` directly clears the history (nothing is patched across an unnamed change). An engine that returns sources outside `only_sources` is refused.
- New trace status `patched`, counted as `SearchResult.searches_patched` (the engine is still called, over the changed sources only).
- Tests: `tests/test_updates.py` (21) and 3 adapter tests (LangChain `$in` / predicate, LlamaIndex `IN` filter); 267 offline tests. The randomized part: 16 randomized 30-step sequences of adds, edits, deletes, revocations and restorations, checked field for field against fresh searches every step.
- Synthetic check (scratch, not a claim): 200 documents, 6 queries, top-5, 10 versions of 1-3 added documents each, 40 seeds: full searches 240 vs 2,400 with plain version bumps; the other 2,160 were patch searches. Additions never touch a cached result, so this is the best case; edits and deletions of retrieved documents rerun.
- Shared file stores: SQLite WAL mode and a busy timeout (default 10 s) on file stores, so several processes on one machine can share one cache file (not network filesystems). Basis rows are inserted race-safely. A multi-process test (4 processes, small cache cap so evictions race with reads) found a real race: a result could be read before its passage text was saved, or its text evicted by another process while still cached here. `IncrementalSearch` now detects missing text and searches again without reuse.
- Not done: a server database (Postgres) store. A shared SQLite file covers one machine; nobody has asked for more.

**Phase 32 pre-registration: revocations of sections that hold no answer (2026-12-21, before any run)**
- Why: in DeltaBench-EDGAR every revocation removes a section holding gold for the question, so it cannot separate exact reuse from the rule "rerun a step only if a revoked source is in its cached result" (`exact_provenance`), and it gave dense revocation-basis reuse nothing to save (Phase 30).
- Variant: `bench/deltabench-edgar-v1/sequences-offtarget.jsonl`, written by `python -m dejarag.eval edgar-offtarget` (seed 31, fixed now). Identical to the original sequences except each revocation withdraws a random section of the same company that holds no gold for the question at that point (sections present in both filings). 140 revocations moved, 72 in the test split. Such a revocation removes no answer, but it changes the BM25 collection statistics of that company's steps.
- Setting as Phase 30: test split (100 sequences, 507 turns), planner R3, bge-m3, no-prefix world, empty cache per sequence, 1 trial. Systems: `full`, `dejarag`, `dq_dense_basis`, `full_dense_basis`, `exact_provenance`, `exact_postfilter`, `exact_scope`, `exact_versioned`.
- Q1, hard requirement: `dejarag` and `dq_dense_basis` have 0 stale turns and `output_key` equal to `full` on 507/507 turns. Any failure is a bug, reported as such.
- Q2, is the provenance rule exact on real data? Count the turns where `exact_provenance`'s `output_key` differs from `full`, by turn kind, and the recall difference. Claim "the provenance rule returns results that differ from a fresh search on real filings" only if at least one turn differs; each differing turn is then checked by hand (which step, which passages moved). Prediction: a few differing turns at or after revocations, and no measurable recall difference (many withdrawn sections are short, e.g. "[Reserved]", and change statistics little).
- Q3, does dense revocation-basis reuse save searches here? Retrieval ops ratio `dq_dense_basis` / `dejarag` with the bootstrap 95% interval over sequences. Claim a saving only if the upper bound is below 1.0. Prediction: savings on revocation turns only, so a small overall ratio below 1. Also reported: `exact_provenance` / `dejarag` (the cost of exactness against the simple rule).
- Nothing is tuned after the run; the variant seed and the systems are fixed here.

**Phase 32 results (2026-12-21; run 20261221T062422Z-35af37, report `results/deltabench/report-edgar-offtarget-20261221T062422Z-35af37.md`)**
- Q1 met: `dejarag` and `dq_dense_basis` have 0 stale turns and `output_key` equal to `full` on 507/507 turns (`full_dense_basis` and `exact_scope` also 507/507).
- Q2, claim holds: `exact_provenance` differs from a fresh search on **4 of 507 turns** (2 sequences, each from the revocation turn onward: revoke_source 2, then replace_entity 1, repeat 1). `exact_postfilter` also 503/507. Checked by hand (rerunning both systems on those sequences):
  - test-0017 (revoked `meta-10k-item5`, Market for Registrant's Common Equity): one passage differs. A fresh search picks Item 8 at offset 12898, the reused result keeps the passage at 12906.
  - test-0137 (revoked `googl-10k-item7a`, market risk): the same passages, in a different order; their fused scores changed slightly (0.0274 vs 0.0271).
  - In both, a section that holds no answer changed the BM25 statistics of that company's steps, and the reused result no longer matched. Recall is unchanged on all 4 turns (0.806 for every system), as predicted: the rule is not exact, but here the differences are small.
- Q3, saving claimed: `dq_dense_basis` / `dejarag` = **0.949 [0.941, 0.956]** retrieval ops (1,518 vs 1,600), all from revocation turns (1.22 vs 2.36 ops). Dense steps whose results miss the withdrawn section are reused; BM25 steps still rerun.
- Price of exactness: `exact_provenance` / `dejarag` = 0.899 [0.884, 0.914]; with dense basis reuse the gap narrows to 1.056 [1.046, 1.065]. So the simple rule is about 5-10% cheaper here and gives a different result from a fresh search on 0.8% of turns.
- Also: `exact_versioned` (ignores permissions) cited a withdrawn section on 1 turn (test-0007, revocation turn). With off-target revocations, unsafe caches are rarely caught citing withdrawn text; the original benchmark (Phase 23) is the one that shows that risk.
- Reading: the two benchmarks answer different questions. The original (answer-bearing revocations) shows what unsafe caches cost in correctness; this variant shows that the cheaper provenance rule is not exact on real filings and where dense revocation-basis reuse pays off. Neither shows exact reuse being cheaper than the provenance rule.
