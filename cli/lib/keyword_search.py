import math
import os
import pickle
import string
from collections import defaultdict
from typing import Any, Counter

from nltk.stem import PorterStemmer

from .search_utils import (
    CACHE_DIR,
    DEFAULT_SEARCH_LIMIT,
    load_movies,
    load_stopwords,
)

DOCMAP_PATH = os.path.join(CACHE_DIR, "docmap.pkl")
INDEX_PATH = os.path.join(CACHE_DIR, "index.pkl")
TERM_FREQUENCIES_PATH = os.path.join(CACHE_DIR, "term_frequencies.pkl")

class InvertedIndex:
    def __init__(self) -> None:
        self.index = defaultdict[str, set](set)
        self.docmap = dict[int, dict[str, Any]]()
        self.term_frequencies = defaultdict[int, Counter](Counter)

    def build(self) -> None:
        movies = load_movies()
        for m in movies:
            mid = int(m["id"])
            self.docmap[mid] = m
            self.__add_document(mid, f"{m['title']} {m['description']}")

    def save(self) -> None:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(INDEX_PATH, "wb") as f:
            pickle.dump(self.index, f)
        with open(DOCMAP_PATH, "wb") as f:
            pickle.dump(self.docmap, f)
        with open(TERM_FREQUENCIES_PATH, "wb") as f:
            pickle.dump(self.term_frequencies, f)

    def load(self) -> None:
        with open(INDEX_PATH, "rb") as f:
            self.index = pickle.load(f)
        with open(DOCMAP_PATH, "rb") as f:
            self.docmap = pickle.load(f)
        with open(TERM_FREQUENCIES_PATH, "rb") as f:
            self.term_frequencies = pickle.load(f)

    def get_documents(self, term: str) -> list[int]:
        indexes = self.index.get(term.lower(), set())
        documents = []
        for index in indexes:
            documents.append(self.docmap[index])
        return sorted(documents, key=lambda d: d["id"])

    def __add_document(self, doc_id: int, text: str) -> None:
        tokenized_text = tokenize_text(text)
        for token in set(tokenized_text):
            self.index[token].add(doc_id)
        self.term_frequencies[doc_id].update(tokenized_text)


    def get_tf(self, doc_id: int, term: str) -> int:
        tokens = tokenize_text(term)
        if len(tokens) != 1:
            raise Exception("only one token")
        return self.term_frequencies[doc_id][tokens[0]]

    def get_idf(self, term: str) -> float:
        tokens = tokenize_text(term)
        if len(tokens) != 1:
            raise Exception("only one token")
        doc_count = len(self.docmap)
        term_doc_count = len(self.index[tokens[0]])
        idf = math.log((doc_count + 1) / (term_doc_count + 1))
        return idf

    def get_bm25_idf(self, term: str) -> float:
        tokens = tokenize_text(term)
        if len(tokens) != 1:
            raise Exception("only one token")
        n = len(self.docmap)
        df = len(self.index[tokens[0]])
        return math.log((n - df + 0.5) / (df + 0.5) + 1)

    def get_bm25_tf(self, doc_id: int, term: str, k1: float) -> float:
        tf = self.get_tf(doc_id, term)
        return (tf * (k1 + 1)) / (tf + k1)


def build_command() -> None:
    idx = InvertedIndex()
    idx.build()
    idx.save()

def search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    idx = InvertedIndex()
    idx.load()
    query_tokens = tokenize_text(query)
    results = []
    for token in query_tokens:
        movies = idx.get_documents(token)
        for movie in movies:
            results.append(movie)
            if len(results) >= limit:
                return results
    return results

def tokenize_text(text) -> list[str]:
    text = preprocessed_text(text)
    words = [word for word in text.split() if word.strip() != ""]
    stop_words = load_stopwords()
    filtered_words = [word for word in words if word not in stop_words]
    words = stem_words(filtered_words)
    return words


def preprocessed_text(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

def has_matching_token(query_tokens: list[str], title_tokens: list[str]) -> bool:
    for query_token in query_tokens:
        for title_token in title_tokens:
            if query_token in title_token:
                return True
    return False

def stem_words(words: list[str]) -> list[str]:
    stemmer = PorterStemmer()
    result = []
    for word in words:
        result.append(stemmer.stem(word))
    return result

def tf_command(doc_id: int, term: str) -> int:
    idx = InvertedIndex()
    idx.load()
    return idx.get_tf(doc_id, term)

def idf_command(term: str) -> float:
    idx = InvertedIndex()
    idx.load()
    return idx.get_idf(term)

def tf_idf_command(doc_id: int, term: str) -> float:
    idx = InvertedIndex()
    idx.load()
    return idx.get_tf(doc_id, term) * idx.get_idf(term)

def bm25_idf_command(term: str) -> float:
    idx = InvertedIndex()
    idx.load()
    return idx.get_bm25_idf(term)

def bm25_tf_command(doc_id: int, term: str, k1: float) -> float:
    idx = InvertedIndex()
    idx.load()
    return idx.get_bm25_tf(doc_id, term, k1)