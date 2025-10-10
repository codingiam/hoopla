#!/usr/bin/env python3

import argparse

from lib.keyword_search import (
        search_command,
        build_command,
        tf_command,
        idf_command,
        tf_idf_command
)

import sys

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("build", help="Build the inverted index")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    tf_parser = subparsers.add_parser("tf", help="Term frequency")
    tf_parser.add_argument("doc_id", type=int, help="Document ID")
    tf_parser.add_argument("term", type=str, help="Term to get frequency for")

    idf_parser = subparsers.add_parser("idf", help="Inverse Document Frequency")
    idf_parser.add_argument("term", type=str, help="Term to get inverse document frequency for")

    tfidf_parser = subparsers.add_parser("tfidf", help="TF-IDF")
    tfidf_parser.add_argument("doc_id", type=int, help="Document ID")
    tfidf_parser.add_argument("term", type=str, help="Term to get tfidf")

    args = parser.parse_args()

    match args.command:
        case "build":
            print("Building inverted index...")
            build_command()
            print("Inverted index built successfully.")
        case "tf":
            freq = tf_command(args.doc_id, args.term)
            print(f"{args.term} frequency in {args.doc_id}: {freq}")
        case "idf":
            idf_freq = idf_command(args.term)
            print(f"{args.term} idf frequency: {idf_freq:.2f}")
        case "tfidf":
            tf_idf = tf_idf_command(args.doc_id, args.term)
            print(f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}")
        case "search":
            query = args.query
            print(f"Searching for: {query}")
            movies = search_command(query)
            for i, m in enumerate(movies):
                print(f"{i+1}. ({m['id']}) {m['title']}")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
