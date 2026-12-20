"""Optional adapters for RAG frameworks. Each module imports its framework lazily-by-module:
importing `dejarag` never imports LangChain or LlamaIndex.

- `dejarag.integrations.langchain` (`pip install "dejarag[langchain]"`)
- `dejarag.integrations.llamaindex` (`pip install "dejarag[llamaindex]"`)

Each offers both directions:
- your vector store -> an `ExternalRetriever` that DejaRAG can cache safely;
- an `IncrementalSearch` -> a retriever you can use in that framework's chains.
"""
