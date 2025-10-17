import os
from typing import Any

from lib.hybrid_search import rrf_search

from dotenv import load_dotenv
from google import genai

from lib.search_utils import DEFAULT_SEARCH_LIMIT, RRF_K

load_dotenv()

api_key = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)
model = "gemini-2.0-flash-001"

def rag_query(query: str, results: dict[str, Any]) -> str:
    docs = ""
    for result in results["results"]:
        docs += f"{result['title']}: {result['document']}\n\n"

    prompt = f"""Answer the question or provide information based on the provided documents. This should be tailored to Hoopla users. Hoopla is a movie streaming service. Provide a comprehensive answer that addresses the query:

Query: {query}

Documents:
{docs}
"""

    response = client.models.generate_content(model=model, contents=prompt)
    return (response.text or "").strip()


def rag_command(query: str):
    print("Search Results:")
    results = rrf_search(query, RRF_K, DEFAULT_SEARCH_LIMIT)
    for result in results["results"]:
        print(f"  - {result['title']}")
    print()
    print("RAG Response:")
    response = rag_query(query, results)
    print(response)