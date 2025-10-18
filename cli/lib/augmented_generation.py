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

def summarize_query(query: str, results: dict[str, Any]) -> str:
    docs = ""
    for result in results["results"]:
        docs += f"{result['title']}: {result['document']}\n\n"

    prompt = f"""
Provide information useful to this query by synthesizing information from multiple search results in detail.
The goal is to provide comprehensive information so that users know what their options are.
Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.
This should be tailored to Hoopla users. Hoopla is a movie streaming service.
Query: {query}
Search Results:
{docs}
Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:
"""

    response = client.models.generate_content(model=model, contents=prompt)
    return (response.text or "").strip()

def summarize_command(query: str, limit: int):
    print("Search Results:")
    results = rrf_search(query, RRF_K, limit)
    for result in results["results"]:
        print(f"  - {result['title']}")
    print()
    print("LLM Summary:")
    response = summarize_query(query, results)
    print(response)

def citations_query(query: str, results: dict[str, Any]) -> str:
    docs = ""
    for result in results["results"]:
        docs += f"{result['title']}: {result['document']}\n\n"

    prompt = f"""Answer the question or provide information based on the provided documents.

This should be tailored to Hoopla users. Hoopla is a movie streaming service.

If not enough information is available to give a good answer, say so but give as good of an answer as you can while citing the sources you have.

Query: {query}

Documents:
{docs}

Instructions:
- Provide a comprehensive answer that addresses the query
- Cite sources using [1], [2], etc. format when referencing information
- If sources disagree, mention the different viewpoints
- If the answer isn't in the documents, say "I don't have enough information"
- Be direct and informative

Answer:"""

    response = client.models.generate_content(model=model, contents=prompt)
    return (response.text or "").strip()

def citations_command(query: str, limit: int):
    print("Search Results:")
    results = rrf_search(query, RRF_K, limit)
    for result in results["results"]:
        print(f"  - {result['title']}")
    print()
    print("LLM Answer:")
    response = citations_query(query, results)
    print(response)

def question_query(query: str, results: dict[str, Any]) -> str:
    docs = ""
    for result in results["results"]:
        docs += f"{result['title']}: {result['document']}\n\n"

    prompt = f"""Answer the user's question based on the provided movies that are available on Hoopla.

This should be tailored to Hoopla users. Hoopla is a movie streaming service.

Question: {query}

Documents:
{docs}

Instructions:
- Answer questions directly and concisely
- Be casual and conversational
- Don't be cringe or hype-y
- Talk like a normal person would in a chat conversation

Answer:"""

    response = client.models.generate_content(model=model, contents=prompt)
    return (response.text or "").strip()

def question_command(query: str, limit: int):
    print("Search Results:")
    results = rrf_search(query, RRF_K, limit)
    for result in results["results"]:
        print(f"  - {result['title']}")
    print()
    print("Answer:")
    response = question_query(query, results)
    print(response)


