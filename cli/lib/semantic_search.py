import os
from idlelib import query

from sentence_transformers import SentenceTransformer
import numpy as np

from lib.search_utils import PROJECT_ROOT, load_movies

MOVIE_EMBEDDINGS_PATH = os.path.join(PROJECT_ROOT, "cache", "movie_embeddings.npy")

class SemanticSearch:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.embeddings = None
        self.documents = None
        self.document_map = dict()

    def generate_embedding(self, text: str):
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