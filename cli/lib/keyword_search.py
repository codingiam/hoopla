from .search_utils import (
    DEFAULT_SEARCH_LIMIT,
    load_movies,
)
import string


def search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    query = preprocessed_text(query)
    movies = load_movies()
    results = []
    for movie in movies:
        title = preprocessed_text(movie["title"])
        if query in title:
            results.append(movie)
            if len(results) >= limit:
                break
    return results

def preprocessed_text(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text
