"""DeltaBench CLI.

python -m dejarag.eval generate [--n 300]           write dataset files to bench/
python -m dejarag.eval oracle [--trials 3] [--n N]   run oracle track, append log, report
python -m dejarag.eval e2e --n 10 [--model M]        run e2e track (local Ollama), report
python -m dejarag.eval report LOG [--run-id ID]      regenerate a report from a log
python -m dejarag.eval paraphrase-sheet --seq-seed 29 [--n 40] [--k 15] [--out PATH]
python -m dejarag.eval compile --texts SHEET ...     compile track on reworded messages
python -m dejarag.eval edgar-probe                   EDGAR feasibility (needs SEC_USER_AGENT)
python -m dejarag.eval edgar-build [--no-context]    fetch + build the EDGAR world (data/edgar)
python -m dejarag.eval edgar-generate [--n 200]      write EDGAR sequences to bench/
python -m dejarag.eval oracle --bench edgar ...      oracle track on the EDGAR world
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from dejarag.eval.report import write_report
from dejarag.eval.runner import run_e2e, run_oracle
from dejarag.eval.synth import DATASET_VERSION, build_world, generate_sequences

BENCH = Path("bench") / DATASET_VERSION
RESULTS = Path("results") / "deltabench"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(n: int, world_seed: int, seq_seed: int) -> None:
    world = build_world(world_seed)
    seqs = generate_sequences(world, n, seq_seed)
    BENCH.mkdir(parents=True, exist_ok=True)
    for snap in (0, 1):
        docs = [d.model_dump(mode="json") for d in world.corpus(snap).documents]
        (BENCH / f"corpus_v{snap}.json").write_text(json.dumps(docs, indent=1), encoding="utf-8")
    with (BENCH / "sequences.jsonl").open("w", encoding="utf-8") as f:
        for s in seqs:
            f.write(s.model_dump_json() + "\n")
    manifest = {
        "dataset": DATASET_VERSION,
        "world_seed": world_seed,
        "sequence_seed": seq_seed,
        "n_sequences": n,
        "changed_entities_v1": sorted(world.changed_entities),
        "sha256": {p.name: _sha(p) for p in sorted(BENCH.glob("*")) if p.name != "manifest.json"},
    }
    (BENCH / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {BENCH} ({n} sequences, {sum(len(s.steps) for s in seqs)} turns)")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m dejarag.eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--n", type=int, default=300)
    for p in (g,):
        p.add_argument("--world-seed", type=int, default=7)
        p.add_argument("--seq-seed", type=int, default=11)
    o = sub.add_parser("oracle")
    o.add_argument("--n", type=int, default=300)
    o.add_argument("--trials", type=int, default=3)
    o.add_argument("--warm", action="store_true")
    o.add_argument("--planner", default="A", choices=["A", "B", "C", "D", "R1", "R2", "R3", "R3X"])
    o.add_argument("--split", default="all", choices=["all", "dev", "test"])
    o.add_argument("--systems", nargs="*")
    o.add_argument("--world-seed", type=int, default=7)
    o.add_argument("--seq-seed", type=int, default=11)
    o.add_argument("--bench", default="synth", choices=["synth", "edgar"])
    o.add_argument("--edgar-root", type=Path, help="EDGAR world dir (default: context build)")
    o.add_argument(
        "--variant",
        default="",
        choices=["", "offtarget"],
        help="EDGAR sequence variant: offtarget = revocations of sections holding no gold",
    )
    o.add_argument(
        "--embedder", default="hashing", help="'hashing' or an Ollama model, e.g. bge-m3"
    )
    eb = sub.add_parser("edgar-build")
    eb.add_argument("--no-context", action="store_true")
    eg = sub.add_parser("edgar-generate")
    eg.add_argument("--n", type=int, default=200)
    eg.add_argument("--seq-seed", type=int, default=11)
    eo = sub.add_parser("edgar-offtarget", help="write the off-target revocation variant")
    eo.add_argument("--edgar-root", type=Path, help="EDGAR world dir (default: context build)")
    eo.add_argument("--seed", type=int, default=31)
    e = sub.add_parser("e2e")
    e.add_argument("--n", type=int, default=10)
    e.add_argument("--model", default="qwen3.5:4b")
    e.add_argument("--world-seed", type=int, default=7)
    e.add_argument("--seq-seed", type=int, default=11)
    e.add_argument("--bench", default="synth", choices=["synth", "edgar"])
    e.add_argument("--edgar-root", type=Path, help="EDGAR world dir (default: no-prefix)")
    e.add_argument("--embedder", default="hashing", help="'hashing' or an Ollama model")
    e.add_argument("--split", default="test", choices=["all", "dev", "test"])
    # EDGAR-only options; defaults are the Phase 20 selection (project.md). Earlier runs:
    # --max-evidence 12 --no-headers --num-ctx 4096.
    e.add_argument("--answers", default="facts", choices=["sentences", "facts"])
    e.add_argument("--num-ctx", type=int, default=16384)
    e.add_argument("--max-evidence", type=int, default=40)
    e.add_argument("--skip", type=int, default=0, help="skip the first N sequences")
    e.add_argument(
        "--headers",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="show table headers to the answerer (default: on for facts)",
    )
    e.add_argument("--planner", default=None, help="planner variant (default: library default)")
    c = sub.add_parser("compile")
    c.add_argument("--n", type=int, default=40)
    c.add_argument("--model", default="qwen3.5:4b")
    c.add_argument("--world-seed", type=int, default=7)
    c.add_argument("--seq-seed", type=int, default=11)
    c.add_argument(
        "--compare", action="store_true", help="run ungrounded and grounded on the same sequences"
    )
    c.add_argument("--texts", type=Path, help="filled paraphrase sheet replacing message texts")
    ps = sub.add_parser("paraphrase-sheet")
    ps.add_argument("--n", type=int, default=40)
    ps.add_argument("--k", type=int, default=15)
    ps.add_argument("--world-seed", type=int, default=7)
    ps.add_argument("--seq-seed", type=int, default=29)
    ps.add_argument("--out", type=Path, default=Path("bench") / "paraphrase-v1" / "sheet.md")
    sub.add_parser("edgar-probe")
    r = sub.add_parser("report")
    r.add_argument("log", type=Path)
    r.add_argument("--run-id")
    args = ap.parse_args()

    if args.cmd == "generate":
        generate(args.n, args.world_seed, args.seq_seed)
        return
    if args.cmd == "edgar-build":
        from dejarag.eval.edgar_bench import BUILD_ROOT, build

        root = BUILD_ROOT
        if args.no_context:
            root = BUILD_ROOT.with_name(BUILD_ROOT.name + "-nocontext")
        m = asyncio.run(build(root, context=not args.no_context))
        print(f"{root}: {len(m['companies'])} companies, skipped {m['skipped']}")
        return
    if args.cmd == "edgar-generate":
        from dejarag.eval.edgar_bench import BENCH_DIR, EdgarWorld
        from dejarag.eval.edgar_bench import generate_sequences as edgar_sequences

        ew = EdgarWorld()
        eseqs = edgar_sequences(ew, args.n, args.seq_seed)
        BENCH_DIR.mkdir(parents=True, exist_ok=True)
        with (BENCH_DIR / "sequences.jsonl").open("w", encoding="utf-8") as fh:
            for q in eseqs:
                fh.write(q.model_dump_json() + "\n")
        (BENCH_DIR / "world-manifest.json").write_text(
            json.dumps(ew.manifest, indent=1), encoding="utf-8"
        )
        n_turns = sum(len(q.steps) for q in eseqs)
        print(f"wrote {BENCH_DIR} ({len(eseqs)} sequences, {n_turns} turns)")
        return
    if args.cmd == "edgar-offtarget":
        from dejarag.eval.edgar_bench import BENCH_DIR, BUILD_ROOT, EdgarWorld, offtarget_variant
        from dejarag.eval.synth import Sequence

        ew = EdgarWorld(args.edgar_root or BUILD_ROOT)
        lines = (BENCH_DIR / "sequences.jsonl").read_text(encoding="utf-8").splitlines()
        base = [Sequence.model_validate_json(x) for x in lines if x.strip()]
        variant = offtarget_variant(ew, base, args.seed)
        with (BENCH_DIR / "sequences-offtarget.jsonl").open("w", encoding="utf-8") as fh:
            for q in variant:
                fh.write(q.model_dump_json() + "\n")
        changed = sum(
            a.event != b.event
            for qa, qb in zip(base, variant, strict=True)
            for a, b in zip(qa.steps, qb.steps, strict=True)
        )
        print(f"wrote {BENCH_DIR / 'sequences-offtarget.jsonl'} ({changed} revocations moved)")
        return
    if args.cmd == "oracle" and args.bench == "edgar":
        from dejarag.eval.edgar_bench import BENCH_DIR, BUILD_ROOT, EdgarWorld
        from dejarag.eval.synth import Sequence

        ew = EdgarWorld(args.edgar_root or BUILD_ROOT)
        emb = None
        if args.embedder != "hashing":
            from dejarag.llm.ollama import OllamaEmbedder
            from dejarag.operators.embedding import CachedEmbedder

            inner = asyncio.run(OllamaEmbedder.connect(args.embedder))
            emb = CachedEmbedder(inner, str(Path("data") / "edgar" / "embeddings.sqlite3"))
        suffix = f"-{args.variant}" if args.variant else ""
        seq_file = BENCH_DIR / f"sequences{suffix}.jsonl"
        lines = seq_file.read_text(encoding="utf-8").splitlines()
        eseqs = [Sequence.model_validate_json(x) for x in lines if x.strip()]
        if args.split != "all":
            eseqs = [q for q in eseqs if q.split == args.split]
        RESULTS.mkdir(parents=True, exist_ok=True)
        log = RESULTS / f"oracle-edgar{suffix}.jsonl"
        run_id = asyncio.run(
            run_oracle(
                ew,
                eseqs,
                log,
                systems=args.systems,
                trials=args.trials,
                warm=args.warm,
                planner_variant=args.planner,
                embedder=emb,
            )
        )
        out = write_report(log, RESULTS / f"report-edgar{suffix}-{run_id}.md", run_id)
        print(f"run {run_id}\nlog {log}\nreport {out}")
        return
    if args.cmd == "e2e" and args.bench == "edgar":
        from dejarag.eval.edgar_bench import BENCH_DIR, NOCONTEXT_ROOT, EdgarWorld
        from dejarag.eval.synth import Sequence
        from dejarag.llm.ollama import OllamaEmbedder, OllamaLLM
        from dejarag.operators.embedding import CachedEmbedder

        ew = EdgarWorld(args.edgar_root or NOCONTEXT_ROOT)
        lines = (BENCH_DIR / "sequences.jsonl").read_text(encoding="utf-8").splitlines()
        eseqs = [Sequence.model_validate_json(x) for x in lines if x.strip()]
        if args.split != "all":
            eseqs = [q for q in eseqs if q.split == args.split]
        eseqs = eseqs[args.skip : args.skip + args.n]
        RESULTS.mkdir(parents=True, exist_ok=True)
        log = RESULTS / "e2e-edgar.jsonl"

        async def go_edgar() -> str:
            llm = await OllamaLLM.connect(args.model)
            llm.num_ctx = args.num_ctx
            emb = None
            if args.embedder != "hashing":
                inner = await OllamaEmbedder.connect(args.embedder)
                emb = CachedEmbedder(inner, str(Path("data") / "edgar" / "embeddings.sqlite3"))
            return await run_e2e(
                ew,
                eseqs,
                llm,
                log,
                embedder=emb,
                answers=args.answers,
                headers=args.answers == "facts" if args.headers is None else args.headers,
                max_evidence=args.max_evidence,
                planner_variant=args.planner,
            )

        run_id = asyncio.run(go_edgar())
        out = write_report(log, RESULTS / f"report-edgar{suffix}-{run_id}.md", run_id)
        print(f"run {run_id}\nlog {log}\nreport {out}")
        return
    if args.cmd == "edgar-probe":
        from dejarag.eval.edgar_probe import run_probe

        rep = asyncio.run(run_probe(Path("data") / "edgar" / "probe.json"))
        print(json.dumps(rep["summary"], indent=1))
        return
    if args.cmd == "report":
        out = args.log.with_name(f"report-{args.run_id or 'latest'}.md")
        print(write_report(args.log, out, args.run_id))
        return
    world = build_world(args.world_seed)
    seqs = generate_sequences(world, max(args.n, 1), args.seq_seed)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.cmd == "paraphrase-sheet":
        from dejarag.eval.paraphrase import build_sheet, select

        chosen = select(seqs, args.k)
        src = f"world seed {args.world_seed}, sequence seed {args.seq_seed}, first {args.n}"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(build_sheet(world, chosen, src), encoding="utf-8")
        turns = sum(len(q.steps) for q in chosen)
        print(f"wrote {args.out} ({len(chosen)} conversations, {turns} messages)")
        return
    if args.cmd == "compile":
        from dejarag.eval.report import write_compile_report
        from dejarag.eval.runner import run_compile
        from dejarag.llm.ollama import OllamaLLM

        log = RESULTS / "compile.jsonl"
        if args.texts is not None:
            from dejarag.eval.paraphrase import apply_texts, parse_sheet

            seqs = apply_texts(seqs, parse_sheet(args.texts.read_text(encoding="utf-8")))
            if not seqs:
                raise SystemExit(f"{args.texts}: no fully answered conversation")
            log = RESULTS / "compile-paraphrase.jsonl"
            print(f"{len(seqs)} answered conversations from {args.texts}")

        async def go_compile() -> list[str]:
            llm = await OllamaLLM.connect(args.model)
            ids = []
            for g in [False, True] if args.compare else [True]:
                ids.append(await run_compile(world, seqs, llm, log, grounding=g))
            return ids

        ids = asyncio.run(go_compile())
        out = write_compile_report(log, RESULTS / f"report-{ids[-1]}.md", ids)
        print(f"runs {ids}\nlog {log}\nreport {out}")
        return
    if args.cmd == "oracle":
        log = RESULTS / ("oracle-warm.jsonl" if args.warm else "oracle.jsonl")
        if args.split != "all":
            seqs = [s for s in seqs if s.split == args.split]
        run_id = asyncio.run(
            run_oracle(
                world,
                seqs,
                log,
                systems=args.systems,
                trials=args.trials,
                warm=args.warm,
                planner_variant=args.planner,
            )
        )
    else:
        from dejarag.llm.ollama import OllamaLLM

        log = RESULTS / "e2e.jsonl"

        async def go() -> str:
            llm = await OllamaLLM.connect(args.model)
            return await run_e2e(world, seqs, llm, log)

        run_id = asyncio.run(go())
    out = write_report(log, RESULTS / f"report-{run_id}.md", run_id)
    print(f"run {run_id}\nlog {log}\nreport {out}")


if __name__ == "__main__":
    main()
