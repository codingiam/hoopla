import argparse

from lib.augmented_generation import rag_command, summarize_command, citations_command, question_command

def main():
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser( "rag", help="Perform RAG (search + generate answer)")
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    summarize_parser = subparsers.add_parser("summarize", help="")
    summarize_parser.add_argument("query", type=str, help="")
    summarize_parser.add_argument("--limit", type=int, nargs='?', default=5, help="")

    citations_parser = subparsers.add_parser("citations", help="")
    citations_parser.add_argument("query", type=str, help="")
    citations_parser.add_argument("--limit", type=int, nargs='?', default=5, help="")

    question_parser = subparsers.add_parser("question", help="")
    question_parser.add_argument("query", type=str, help="")
    question_parser.add_argument("--limit", type=int, nargs='?', default=5, help="")

    args = parser.parse_args()

    match args.command:
        case "question":
            query = args.query
            limit = args.limit
            question_command(query, limit)
        case "citations":
            query = args.query
            limit = args.limit
            citations_command(query, limit)
        case "summarize":
            query = args.query
            limit = args.limit
            summarize_command(query, limit)
        case "rag":
            query = args.query
            rag_command(query)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
