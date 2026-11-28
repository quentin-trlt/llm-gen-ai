"""CLI for repeatable ingestion, graph creation, queries, and evaluation."""
import argparse
import json
from pathlib import Path

from . import config
from .evaluation import evaluate_cases, load_cases
from .data import get_data
from .graph import build_from_seed, extract_graph, load_graph, save_graph
from .indexing import build_index, load_index
from .providers import get_provider
from .rag_pipeline import run
from .ragas_eval import score as ragas_score


def write_json(value, path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Lab 6 advanced RAG and GraphRAG")
    commands = parser.add_subparsers(dest="command", required=True)

    data_p = commands.add_parser("get-data", help="download the 24-paper technical corpus")
    data_p.add_argument("--manifest", default="data/pdf_sources.json")
    data_p.add_argument("--output", default="data/pdfs")
    data_p.add_argument("--limit", type=int)

    index_p = commands.add_parser("index")
    index_p.add_argument("--data", default="data/corpus")
    index_p.add_argument("--index", default="artifacts/index.json")
    index_p.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    index_p.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    index_p.add_argument("--max-pages", type=int, default=config.MAX_PAGES_PER_PDF)
    index_p.add_argument("--max-chunks", type=int, default=config.MAX_CHUNKS)
    index_p.add_argument("--max-chunks-per-source", type=int, default=config.MAX_CHUNKS_PER_SOURCE)
    index_p.add_argument("--no-ocr", action="store_true")

    graph_p = commands.add_parser("graph-build")
    graph_p.add_argument("--seed")
    graph_p.add_argument("--extract", action="store_true")
    graph_p.add_argument("--index", default="artifacts/index.json")
    graph_p.add_argument("--output", default="artifacts/graph.json")

    query_p = commands.add_parser("query")
    query_p.add_argument("question")
    query_p.add_argument("--mode", choices=["dense", "hybrid", "graph"], default="dense")
    query_p.add_argument("--index", default="artifacts/index.json")
    query_p.add_argument("--graph", default="artifacts/graph.json")
    query_p.add_argument("--top-k", type=int, default=config.TOP_K)

    for name in ("evaluate", "ragas"):
        p = commands.add_parser(name)
        p.add_argument("--cases", default="examples/eval_cases.json")
        p.add_argument("--index", default="artifacts/index.json")
        p.add_argument("--graph", default="artifacts/graph.json")
        p.add_argument("--mode", choices=["dense", "hybrid", "graph"], default="hybrid")
        p.add_argument("--top-k", type=int, default=config.TOP_K)
        p.add_argument("--output", default="artifacts/evaluation.json")
    evaluate_p = commands.choices["evaluate"]
    evaluate_p.add_argument("--modes", nargs="+", choices=["dense", "hybrid", "graph"])

    args = parser.parse_args()
    try:
        if args.command == "get-data":
            report = get_data(args.output, args.manifest, args.limit)
            print(json.dumps(report, indent=2))
            if report["failed"]:
                parser.exit(1, "Some PDFs failed. Rerun get-data to resume.\n")
            return
        if args.command == "graph-build" and args.seed:
            graph = build_from_seed(args.seed)
            save_graph(graph, args.output)
            print(json.dumps({"nodes": len(graph["nodes"]), "edges": len(graph["edges"]),
                              "output": args.output}, indent=2))
            return
        provider = get_provider()
        if args.command == "index":
            payload = build_index(
                args.data, args.index, provider, args.chunk_size, args.overlap,
                args.max_pages, args.max_chunks, args.max_chunks_per_source,
                not args.no_ocr, config.OCR_MIN_CHARS, config.OCR_DPI, config.OCR_LANGUAGE,
            )
            print(json.dumps({"chunks": len(payload["chunks"]),
                              "embedding_id": payload["embedding_id"],
                              "warnings": payload["warnings"]}, indent=2))
            return
        if args.command == "graph-build":
            if args.extract:
                payload = load_index(args.index, provider)
                graph = extract_graph(payload["chunks"], provider, config.MAX_GRAPH_CHUNKS)
            else:
                parser.error("Choose --seed FILE or --extract")
            save_graph(graph, args.output)
            print(json.dumps({"nodes": len(graph["nodes"]), "edges": len(graph["edges"]),
                              "output": args.output}, indent=2))
            return
        payload = load_index(args.index, provider)
        modes = getattr(args, "modes", None) or [args.mode]
        graph = load_graph(args.graph) if "graph" in modes else None
        if args.command == "query":
            result = run(args.question, payload["chunks"], provider, args.mode, graph, args.top_k)
            print(json.dumps(result, indent=2))
            return
        cases = load_cases(args.cases)
        if args.command == "evaluate":
            modes = args.modes or [args.mode]
            report = {
                mode: evaluate_cases(cases, payload["chunks"], provider, mode, graph, args.top_k)
                for mode in modes
            }
            write_json(report, args.output)
            print(json.dumps({"modes": modes, "output": args.output}, indent=2))
            return
        rows = evaluate_cases(cases, payload["chunks"], provider, args.mode, graph, args.top_k)
        name = config.provider_name()
        scores = ragas_score(
            rows, name, provider.model,
            ollama_url=config.setting("OLLAMA_BASE_URL") if name == "ollama" else None,
            vertex_project=config.setting("VERTEX_PROJECT_ID") if name == "vertex" else None,
            vertex_location=config.setting("VERTEX_LOCATION") if name == "vertex" else None,
        )
        write_json({"mode": args.mode, "scores": scores}, args.output)
        print(json.dumps({"output": args.output, "scores": scores}, indent=2))
    except NotImplementedError as exc:
        parser.exit(1, f"Student exercise incomplete: {exc}\n")
    except Exception as exc:
        parser.exit(1, f"Lab 6 error: {exc}\n")


if __name__ == "__main__":
    main()
