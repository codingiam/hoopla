#!/usr/bin/env python3

import argparse

from lib.semantic_search import verify_model, embed_text, verify_embeddings, embed_query_text, search_command, \
    chunk_command, semantic_chunk_command, embed_chunks_command, search_chunked_command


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

    chunk_parser = subparsers.add_parser("chunk", help="")
    chunk_parser.add_argument("text", type=str, help="")
    chunk_parser.add_argument("--chunk-size", type=int, nargs='?', default=200, help="")
    chunk_parser.add_argument("--overlap", type=int, nargs='?', default=0, help="")

    semantic_chunk_parser = subparsers.add_parser("semantic_chunk", help="")
    semantic_chunk_parser.add_argument("text", type=str, help="")
    semantic_chunk_parser.add_argument("--max-chunk-size", type=int, nargs='?', default=4, help="")
    semantic_chunk_parser.add_argument("--overlap", type=int, nargs='?', default=0, help="")

    subparsers.add_parser("embed_chunks", help="")

    search_chunked_parser = subparsers.add_parser("search_chunked", help="Search using chunked embeddings")
    search_chunked_parser.add_argument("query", type=str, help="Search query")
    search_chunked_parser.add_argument( "--limit", type=int, default=5, help="Number of results to return")

    args = parser.parse_args()

    match args.command:
        case "search_chunked":
            result = search_chunked_command(args.query, args.limit)
            print(f"Query: {result['query']}")
            print("Results:")
            for i, res in enumerate(result["results"], 1):
                print(f"\n{i}. {res['title']} (score: {res['score']:.4f})")
                print(f"   {res['document']}...")
        case "embed_chunks":
            embeddings = embed_chunks_command()
            print(f"Generated {len(embeddings)} chunked embeddings")
        case "semantic_chunk":
            text = args.text
            max_chunk_size = args.max_chunk_size
            overlap = args.overlap
            print(f"Semantically chunking {len(text)} characters")
            chunks = semantic_chunk_command(text, max_chunk_size, overlap)
            for i, chunk in enumerate(chunks):
                print(f"{i+1}. {chunk}")
        case "chunk":
            text = args.text
            chunk_size = args.chunk_size
            overlap = args.overlap
            chunk_command(text, chunk_size, overlap)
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
