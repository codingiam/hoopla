import argparse
import json
from pathlib import Path

from lib.hybrid_search import rrf_search

def evaluate_command(limit: int) -> dict:
    dataset = json.loads(Path('data/golden_dataset.json').read_text())

    results_by_query = {}
    test_cases = dataset["test_cases"]
    for test_case in test_cases:
        query = test_case["query"]
        relevant_docs = test_case["relevant_docs"]
        results = rrf_search(query, 60, limit, None, None)["results"]
        retrieved = []
        relevant = []
        for result in results:
            title = result["title"]
            retrieved.append(title)
            if title in relevant_docs:
                relevant.append(title)
        total_retrieved = len(retrieved)
        relevant_retrieved = len(relevant)
        precision = relevant_retrieved / total_retrieved
        total_relevant = len(relevant_docs)
        recall = relevant_retrieved / total_relevant
        f1 = 2 * (precision * recall) / (precision + recall)
        results_by_query[query] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "retrieved": retrieved,
            "relevant": relevant_docs,
        }

    return {
        "test_cases_count": len(test_cases),
        "limit": limit,
        "results": results_by_query,
    }

def main():
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of results to evaluate (k for precision@k, recall@k)",
    )

    args = parser.parse_args()
    limit = args.limit

    result = evaluate_command(limit)

    print(f"k={limit}\n")
    for query, res in result["results"].items():
        print(f"- Query: {query}")
        print(f"  - Precision@{args.limit}: {res['precision']:.4f}")
        print(f"  - Recall@{args.limit}: {res['recall']:.4f}")
        print(f"  - F1 Score: {res['f1_score']:.4f}")
        print(f"  - Retrieved: {', '.join(res['retrieved'])}")
        print(f"  - Relevant: {', '.join(res['relevant'])}")
        print()


if __name__ == "__main__":
    main()