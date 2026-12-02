# DeltaBench e2e report: e2e-20261202T163227Z-d9c7ad

Dataset `deltabench-edgar-v1`, embedder `ollama-embed/bge-m3@7907646426070047a77226ac3e684fbbe8410524f7b4a74d02837e43f2146bab`, planner R3X, answers facts. Model `ollama/qwen3.5:4b@d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`, 20 sequences, 102 turns (0 failed to compile or were superseded). Single run; temperature 0. Compiler errors propagate (later turns revise the committed intent).

Intent exact match compares the whole intent. Plan-equivalent match ignores `task`, which the planner does not use, so it measures whether the *plan* was right.

| kind | n | intent exact match | plan-equivalent match | fact recall | citation precision | abstain rate |
|---|---:|---:|---:|---:|---:|---:|
| new | 20 | 1.000 | 1.000 | 0.625 | 0.500 | 0.000 |
| unrelated | 6 | 1.000 | 1.000 | 0.667 | 0.750 | 0.000 |
| revoke_source | 14 | 1.000 | 1.000 | 0.440 | 0.315 | 0.000 |
| replace_entity | 15 | 0.933 | 0.933 | 0.450 | 0.417 | 0.000 |
| add_dimension | 14 | 1.000 | 1.000 | 0.488 | 0.470 | 0.000 |
| add_entity | 7 | 0.857 | 0.857 | 0.560 | 0.571 | 0.000 |
| source_update | 18 | 0.944 | 0.944 | 0.519 | 0.480 | 0.056 |
| repeat | 8 | 1.000 | 1.000 | 0.531 | 0.375 | 0.000 |
| ALL | 102 | 0.971 | 0.971 | 0.527 | 0.465 | 0.010 |

Median seconds per turn: compile 3.37, retrieval 0.076, generation 4.68.
