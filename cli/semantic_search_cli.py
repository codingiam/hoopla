#!/usr/bin/env python3

import argparse

from lib.semantic_search import verify_model, embed_text, verify_embeddings, embed_query_text, search_command

def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("verify", help="Verify")

    embed_text_parser = subparsers.add_parser("embed_text", help="")
    embed_text_parser.add_argument("text", type=str, help="")

    subparsers.add_parser("verify_embeddings", help="Verify embeddings")

    embedquery_parser = subparsers.add_parser("embedquery", help="Embed query")
    embedquery_parser.add_argument("query", type=str, help="")

    search_parser = subparsers.add_parser("search", help="")
    search_parser.add_argument("query", type=str, help="")
    search_parser.add_argument("--limit", type=int, nargs='?', default=5, help="")

    args = parser.parse_args()

    match args.command:
        case "search":
            query = args.query
            limit = args.limit
            search_command(query, limit)
        case "embedquery":
            query = args.query
            embed_query_text(query)
        case "embed_text":
            text = args.text
            embed_text(text)
        case "verify_embeddings":
            verify_embeddings()
        case "verify":
            verify_model()
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()
