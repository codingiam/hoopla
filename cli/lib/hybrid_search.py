import os
import sys

from .keyword_search import InvertedIndex, INDEX_PATH
from .search_utils import load_movies, format_search_result, RRF_K
from .semantic_search import ChunkedSemanticSearch

from google import genai

class HybridSearch:
    def __init__(self, documents):
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(INDEX_PATH):
            self.idx.build()
            self.idx.save()

    def _bm25_search(self, query, limit):
        self.idx.load()
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query: str, alpha: float, limit: int):
        bm25_results = self._bm25_search(query, 500 * limit)
        ss_results = self.semantic_search.search_chunks(query, 500 * limit)

        combined = combine_search_results(bm25_results, ss_results, alpha)
        return combined[:limit]

    def rrf_search(self, query: str, k: int, limit: int = 10) -> list[dict]:
        bm25_results = self._bm25_search(query, limit * 500)
        semantic_results = self.semantic_search.search_chunks(query, limit * 500)

        fused = reciprocal_rank_fusion(bm25_results, semantic_results, k)
        return fused[:limit]

def normalize_scores(scores: list[float]) -> list[float]:
    if len(scores) == 0:
        return []
    min_score = min(scores)
    max_score = max(scores)
    if min_score == max_score:
        normalized_scores = [1.0] * len(scores)
    else:
        normalized_scores = []
        for idx, score in enumerate(scores):
            score = (score - min_score) / (max_score - min_score)
            normalized_scores.append(score)
    return normalized_scores

def weighted_search_command(query: str, alpha: float, limit:int):
    documents = load_movies()
    hs = HybridSearch(documents)
    results = hs.weighted_search(query, alpha, limit)
    for i, doc in enumerate(results, start=1):
        scores = doc["metadata"]
        print(f"{i}. {doc['title']}")
        print(f"   Hybrid Score: {scores.get('score', 0):.4f}")
        print(f"   BM25: {scores['bm25_score']:.4f}, Semantic: {scores['semantic_score']:.4f}")
        print(f"   {doc['document'][:100]}")

def hybrid_score(bm25_score, semantic_score, alpha=0.5):
    return alpha * bm25_score + (1 - alpha) * semantic_score

def normalize_search_results(results: list[dict]) -> list[dict]:
    scores: list[float] = []
    for result in results:
        scores.append(result["score"])

    normalized: list[float] = normalize_scores(scores)
    for i, result in enumerate(results):
        result["normalized_score"] = normalized[i]

    return results

def combine_search_results(bm25_results: list[dict], semantic_results: list[dict], alpha: float) -> list[dict]:
    bm25_normalized = normalize_search_results(bm25_results)
    semantic_normalized = normalize_search_results(semantic_results)

    combined_scores = {}

    for result in bm25_normalized:
        doc_id = result["id"]
        if doc_id not in combined_scores:
            combined_scores[doc_id] = {
                "title": result["title"],
                "document": result["document"],
                "bm25_score": 0.0,
                "semantic_score": 0.0,
            }
        if result["normalized_score"] > combined_scores[doc_id]["bm25_score"]:
            combined_scores[doc_id]["bm25_score"] = result["normalized_score"]

    for result in semantic_normalized:
        doc_id = result["id"]
        if doc_id not in combined_scores:
            combined_scores[doc_id] = {
                "title": result["title"],
                "document": result["document"],
                "bm25_score": 0.0,
                "semantic_score": 0.0,
            }
        if result["normalized_score"] > combined_scores[doc_id]["semantic_score"]:
            combined_scores[doc_id]["semantic_score"] = result["normalized_score"]

    hybrid_results = []
    for doc_id, data in combined_scores.items():
        score_value = hybrid_score(data["bm25_score"], data["semantic_score"], alpha)
        result = format_search_result(
            doc_id=doc_id,
            title=data["title"],
            document=data["document"],
            score=score_value,
            bm25_score=data["bm25_score"],
            semantic_score=data["semantic_score"],
        )
        hybrid_results.append(result)

    return sorted(hybrid_results, key=lambda x: x["score"], reverse=True)

def rrf_score(rank: int, k: int = RRF_K) -> float:
    return 1 / (k + rank)

def reciprocal_rank_fusion(
    bm25_results: list[dict], semantic_results: list[dict], k: int = RRF_K
) -> list[dict]:
    rrf_scores = {}

    for rank, result in enumerate(bm25_results, start=1):
        doc_id = result["id"]
        if doc_id not in rrf_scores:
            rrf_scores[doc_id] = {
                "title": result["title"],
                "document": result["document"],
                "rrf_score": 0.0,
                "bm25_rank": None,
                "semantic_rank": None,
            }
        if rrf_scores[doc_id]["bm25_rank"] is None:
            rrf_scores[doc_id]["bm25_rank"] = rank
            rrf_scores[doc_id]["rrf_score"] += rrf_score(rank, k)

    for rank, result in enumerate(semantic_results, start=1):
        doc_id = result["id"]
        if doc_id not in rrf_scores:
            rrf_scores[doc_id] = {
                "title": result["title"],
                "document": result["document"],
                "rrf_score": 0.0,
                "bm25_rank": None,
                "semantic_rank": None,
            }
        if rrf_scores[doc_id]["semantic_rank"] is None:
            rrf_scores[doc_id]["semantic_rank"] = rank
            rrf_scores[doc_id]["rrf_score"] += rrf_score(rank, k)

    rrf_results = []
    for doc_id, data in rrf_scores.items():
        result = format_search_result(
            doc_id=doc_id,
            title=data["title"],
            document=data["document"],
            score=data["rrf_score"],
            rrf_score=data["rrf_score"],
            bm25_rank=data["bm25_rank"],
            semantic_rank=data["semantic_rank"],
        )
        rrf_results.append(result)

    return sorted(rrf_results, key=lambda x: x["score"], reverse=True)

def rrf_search_command(query: str, k: int, limit: int, method: str):
    if method == "spell":
        enhanced_query = spell_enhance_query(query)
        print(f"Enhanced query ({method}): '{query}' -> '{enhanced_query}'\n")
        query = enhanced_query

    if method == "rewrite":
        enhanced_query = rewrite_enhance_query(query)
        print(f"Enhanced query ({method}): '{query}' -> '{enhanced_query}'\n")
        query = enhanced_query

    documents = load_movies()
    hs = HybridSearch(documents)

    result = {
        "query": query,
        "k": k,
        "results": hs.rrf_search(query, k, limit),
    }

    print(f"Reciprocal Rank Fusion Results for '{result['query']}' (k={result['k']}):")

    for i, res in enumerate(result["results"], 1):
        print(f"{i}. {res['title']}")
        print(f"   RRF Score: {res.get('score', 0):.3f}")
        metadata = res.get("metadata", {})
        ranks = []
        if metadata.get("bm25_rank"):
            ranks.append(f"BM25 Rank: {metadata['bm25_rank']}")
        if metadata.get("semantic_rank"):
            ranks.append(f"Semantic Rank: {metadata['semantic_rank']}")
        if ranks:
            print(f"   {', '.join(ranks)}")
        print(f"   {res['document'][:100]}...")
        print()

def spell_enhance_query(query: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")

    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model="gemini-2.0-flash-001",
        contents=f"""Fix any spelling errors in this movie search query.

Only correct obvious typos. Don't change correctly spelled words.

Query: {query}

If no errors, return the original query.
Corrected:"""
    )

    return response.text.strip()

def rewrite_enhance_query(query: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")

    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model="gemini-2.0-flash-001",
        contents=f"""Rewrite this movie search query to be more specific and searchable.

Original: {query}

Consider:
- Common movie knowledge (famous actors, popular films)
- Genre conventions (horror = scary, animation = cartoon)
- Keep it concise (under 10 words)
- It should be a google style search query that's very specific
- Don't use boolean logic

Examples:

- "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
- "movie about bear in london with marmalade" -> "Paddington London marmalade"
- "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

Rewritten query:"""
    )

    return response.text.strip()
