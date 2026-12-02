# DeltaBench e2e report: e2e-20261202T170455Z-0abace

Dataset `deltabench-edgar-v1`, embedder `ollama-embed/bge-m3@7907646426070047a77226ac3e684fbbe8410524f7b4a74d02837e43f2146bab`, planner R3, answers facts. Model `ollama/qwen3.5:4b@d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`, 20 sequences, 107 turns (0 failed to compile or were superseded). Single run; temperature 0. Compiler errors propagate (later turns revise the committed intent).

Intent exact match compares the whole intent. Plan-equivalent match ignores `task`, which the planner does not use, so it measures whether the *plan* was right.

| kind | n | intent exact match | plan-equivalent match | fact recall | citation precision | abstain rate |
|---|---:|---:|---:|---:|---:|---:|
| new | 20 | 1.000 | 1.000 | 0.600 | 0.625 | 0.000 |
| revoke_source | 13 | 1.000 | 1.000 | 0.442 | 0.513 | 0.000 |
| add_entity | 11 | 1.000 | 1.000 | 0.364 | 0.576 | 0.000 |
| repeat | 10 | 1.000 | 1.000 | 0.533 | 0.583 | 0.000 |
| unrelated | 11 | 1.000 | 1.000 | 0.500 | 0.636 | 0.000 |
| add_dimension | 17 | 1.000 | 1.000 | 0.188 | 0.617 | 0.118 |
| replace_entity | 13 | 1.000 | 1.000 | 0.449 | 0.603 | 0.000 |
| remove_dimension | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| source_update | 10 | 1.000 | 1.000 | 0.283 | 0.567 | 0.000 |
| remove_entity | 1 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| ALL | 107 | 1.000 | 1.000 | 0.425 | 0.591 | 0.019 |

Median seconds per turn: compile 3.53, retrieval 0.096, generation 5.29.
