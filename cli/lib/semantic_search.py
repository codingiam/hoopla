import os
import re
from typing import Any

from sentence_transformers import SentenceTransformer
import numpy as np
from tokenizers.tokenizers import Regex
import json

from lib.search_utils import PROJECT_ROOT, load_movies, DEFAULT_SEARCH_LIMIT, DOCUMENT_PREVIEW_LENGTH, \
    format_search_result

MOVIE_EMBEDDINGS_PATH = os.path.join(PROJECT_ROOT, "cache", "movie_embeddings.npy")
CHUNK_EMBEDDINGS_PATH = os.path.join(PROJECT_ROOT, "cache", "chunk_embeddings.npy")
CHUNK_METADATA_PATH = os.path.join(PROJECT_ROOT, "cache", "chunk_metadata.json")

class SemanticSearch:
    def __init__(self, model_name = 'all-MiniLM-L6-v2') -> None:
        self.model = SentenceTransformer(model_name)
        self.embeddings : np.ndarray[Any] = None
        self.documents : list[dict] = None
        self.document_map : dict[int,dict] = dict()

    def generate_embedding(self, text: str) -> np.ndarray[Any]:
        if not(text.strip()):
            raise ValueError("Text cannot be empty")
        embeddings = self.model.encode([text])
        return embeddings[0]

    def build_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        doc_strs = []
        for doc in self.documents:
            self.document_map[doc['id']] = doc
            doc_str = f"{doc['title']}: {doc['description']}"
            doc_strs.append(doc_str)
        self.embeddings = self.model.encode(doc_strs, show_progress_bar=True)
        np.save(MOVIE_EMBEDDINGS_PATH, self.embeddings)
        return self.embeddings

    def load_or_create_embeddings(self, documents: list[dict]):
        self.documents = documents
        for doc in self.documents:
            self.document_map[doc['id']] = doc
        if os.path.exists(MOVIE_EMBEDDINGS_PATH):
            embeddings = np.load(MOVIE_EMBEDDINGS_PATH)
            if len(documents) == len(embeddings):
                self.embeddings = embeddings
                return self.embeddings
        return self.build_embeddings(documents)

    def search(self, query: str, limit: int) -> list[dict]:
        if self.embeddings is None or not self.embeddings.any():
            raise ValueError("No embeddings loaded. Call `load_or_create_embeddings` first.")

        if self.documents is None or len(self.documents) == 0:
            raise ValueError("No documents loaded. Call `load_or_create_embeddings` first.")

        embedding = self.generate_embedding(query)

        scores = []
        for i, doc_emb in enumerate(self.embeddings):
            similarity = cosine_similarity(embedding, doc_emb)
            scores.append((similarity, self.documents[i]))
        sorted_scores = sorted(scores, key=lambda x: x[0], reverse=True)
        results = []
        for sorted_score, doc in sorted_scores[:limit]:
            results.append({'score': sorted_score, 'title': doc['title'], 'description': doc['description']})
        return results

class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name = 'all-MiniLM-L6-v2') -> None:
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None

    def build_chunk_embeddings(self, documents: list[dict]) -> np.ndarray[Any]:
        self.documents = documents
        for doc in self.documents:
            doc_id = doc['id']
            self.document_map[doc_id] = doc
        chunks : list[str] = []
        chunks_metadata : list[dict] = []
        for movie_idx, doc in enumerate(self.documents):
            if doc['description'].strip() == "":
                continue
            text_chunks = semantic_chunk_command(text = doc['description'], limit = 4, overlap = 1)
            total_chunks = len(text_chunks)
            for chunk_idx, text_chunk in enumerate(text_chunks):
                chunks.append(text_chunk)
                chunks_metadata.append(dict(movie_idx=movie_idx, chunk_idx=chunk_idx, total_chunks=total_chunks))
        self.chunk_embeddings = self.model.encode(chunks, show_progress_bar=True)
        self.chunk_metadata = chunks_metadata
        np.save(CHUNK_EMBEDDINGS_PATH, self.chunk_embeddings)
        with open(CHUNK_METADATA_PATH, "w") as f:
            json.dump({"chunks": chunks_metadata, "total_chunks": len(chunks)}, f, indent=2)
        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {}
        for doc in self.documents:
            doc_id = doc['id']
            self.document_map[doc_id] = doc
        if os.path.exists(CHUNK_EMBEDDINGS_PATH) and os.path.exists(CHUNK_METADATA_PATH):
            self.chunk_embeddings = np.load(CHUNK_EMBEDDINGS_PATH)
            with open(CHUNK_METADATA_PATH, "r") as f:
                data = json.load(f)
                self.chunk_metadata = data["chunks"]
            return self.chunk_embeddings
        return self.build_chunk_embeddings(documents)

    def search_chunks(self, query: str, limit: int = 10) -> list[dict]:
        if self.chunk_embeddings is None or self.chunk_metadata is None:
            raise ValueError( )

        query_embedding = self.generate_embedding(query)

        chunk_scores = []
        for i, chunk_embedding in enumerate(self.chunk_embeddings):
            similarity = cosine_similarity(query_embedding, chunk_embedding)
            chunk_scores.append(
                {
                    "chunk_idx": i,
                    "movie_idx": self.chunk_metadata[i]["movie_idx"],
                    "score": similarity,
                }
            )

        movie_scores = {}
        for chunk_score in chunk_scores:
            movie_idx = chunk_score["movie_idx"]
            if movie_idx not in movie_scores or chunk_score["score"] > movie_scores[movie_idx]:
                movie_scores[movie_idx] = chunk_score["score"]

        sorted_movies = sorted(movie_scores.items(), key=lambda x: x[1], reverse=True)

        results = []
        for movie_idx, score in sorted_movies[:limit]:
            doc = self.documents[movie_idx]
            results.append(
                format_search_result(
                    doc_id=doc["id"],
                    title=doc["title"],
                    document=doc["description"][:DOCUMENT_PREVIEW_LENGTH],
                    score=score,
                )
            )

        return results


def verify_model():
    ss = SemanticSearch()
    model = ss.model
    print(f"Model loaded: {model}")
    print(f"Max sequence length: {model.max_seq_length}")

def embed_text(text: str) -> None:
    ss = SemanticSearch()
    embedding = ss.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")

def verify_embeddings() -> None:
    ss = SemanticSearch()
    documents = load_movies()
    embeddings = ss.load_or_create_embeddings(documents)
    print(f"Number of docs:   {len(documents)}")
    print(f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions")

def embed_query_text(query: str) -> None:
    ss = SemanticSearch()
    embedding = ss.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 5 dimensions: {embedding[:5]}")
    print(f"Shape: {embedding.shape}")

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)

def search_command(query: str, limit: int) -> list[dict]:
    ss = SemanticSearch()
    documents = load_movies()
    ss.load_or_create_embeddings(documents)
    results = ss.search(query, limit)

    print(f"Query: {query}")
    print(f"Top {len(results)} results:")
    print()

    for i, result in enumerate(results, 1):
        print(f"{i}. {result['title']} (score: {result['score']:.4f})")
        print(f"   {result['description'][:100]}...")
        print()

    return results

def chunk_command(text: str, limit: int, overlap: int):
    print(f"Chunking {len(text)} characters")
    chunks : list[str] = []
    words = text.split()
    chunk = []
    for word in words:
        if len(chunk) < limit:
            chunk.append(word)
        else:
            chunks.append(" ".join(chunk))
            chunk.append(word)
            chunk = chunk[limit-overlap:]
    if 0 < len(chunk):
        chunks.append(" ".join(chunk))
    for i, chunk in enumerate(chunks):
        print(f"{i+1}. {chunk}")

def semantic_chunk_command(text: str, limit: int, overlap: int) -> list[str]:
    text = text.strip()
    if len(text) == 0:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks : list[str] = []
    chunk = []
    for sentence in list(filter(lambda x: len(x.strip()) > 0, sentences)):
        sentence = sentence.strip()
        if len(sentence) == 0:
            continue
        if len(chunk) < limit:
            chunk.append(sentence)
        else:
            chunks.append(" ".join(chunk))
            chunk = chunk[limit-overlap:]
            chunk.append(sentence)
    if 0 < len(chunk):
        chunks.append(" ".join(chunk))
    return chunks

def embed_chunks_command():
    documents = load_movies()
    css = ChunkedSemanticSearch()
    embeddings = css.load_or_create_chunk_embeddings(documents)
    return embeddings

def search_chunked_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> dict:
    documents = load_movies()
    css = ChunkedSemanticSearch()
    css.load_or_create_chunk_embeddings(documents)
    results = css.search_chunks(query, limit)
    return {"query": query, "results": results}