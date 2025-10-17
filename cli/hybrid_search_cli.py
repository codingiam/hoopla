import argparse

from lib.hybrid_search import normalize_scores, weighted_search_command, rrf_search_command

def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("normalize", help="")
    search_parser.add_argument("scores", nargs="+", type=float, help="")

    weighted_search_parser = subparsers.add_parser("weighted-search", help="")
    weighted_search_parser.add_argument("query", type=str, help="")
    weighted_search_parser.add_argument("--alpha", type=float, nargs='?', default=0.5, help="")
    weighted_search_parser.add_argument("--limit", type=int, nargs='?', default=5, help="")

    rrf_search_parser = subparsers.add_parser("rrf-search", help="")
    rrf_search_parser.add_argument("query", type=str, help="")
    rrf_search_parser.add_argument("--k", type=float, nargs='?', default=60, help="")
    rrf_search_parser.add_argument("--limit", type=int, nargs='?', default=5, help="")
    rrf_search_parser.add_argument( "--enhance", type=str, choices=["spell", "rewrite", "expand"], help="")
    rrf_search_parser.add_argument( "--rerank-method", type=str, choices=["individual", "batch", "cross_encoder"], help="")
    rrf_search_parser.add_argument( "--evaluate", action="store_true", help="")

    args = parser.parse_args()

    match args.command:
        case "rrf-search":
            query = args.query
            k = args.k
            limit = args.limit
            method = args.enhance
            rerank_method = args.rerank_method
            evaluate = args.evaluate
            rrf_search_command(query, k, limit, method, rerank_method, evaluate)
        case "weighted-search":
            query = args.query
            alpha = args.alpha
            limit = args.limit
            weighted_search_command(query, alpha, limit)
        case "normalize":
            scores = normalize_scores(args.scores)
            for score in scores:
                print(f"* {score:.4f}")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()