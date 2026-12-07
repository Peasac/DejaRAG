"""SEC filings demo server: uv run python -m deltaquery.demo [--companies aapl,msft,...]

Needs the EDGAR benchmark build (data/edgar/bench-v1-nocontext) and a local Ollama server with
the chat model and bge-m3. Binds to 127.0.0.1 only (placeholder authentication).
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import uvicorn

from deltaquery.demo.edgar import DEMO_COMPANIES, EdgarDemo, create_demo_app
from deltaquery.llm.ollama import OllamaEmbedder, OllamaLLM
from deltaquery.operators.embedding import CachedEmbedder


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m deltaquery.demo")
    ap.add_argument("--companies", default=",".join(DEMO_COMPANIES), help="comma-separated tickers")
    ap.add_argument("--model", default="qwen3.5:4b", help="Ollama chat model")
    ap.add_argument("--num-ctx", type=int, default=16384, help="model context size")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    async def build() -> EdgarDemo:
        llm = await OllamaLLM.connect(args.model)
        llm.num_ctx = args.num_ctx
        inner = await OllamaEmbedder.connect("bge-m3")
        emb = CachedEmbedder(inner, str(Path("data") / "edgar" / "embeddings.sqlite3"))
        return await EdgarDemo.create(
            llm=llm, embedder=emb, companies=[c.strip().lower() for c in args.companies.split(",")]
        )

    demo = asyncio.run(build())
    print("demo ready: companies", ", ".join(demo.companies))
    uvicorn.run(create_demo_app(demo), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
