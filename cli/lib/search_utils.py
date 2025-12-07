import json
import string
from nltk.stem import PorterStemmer
from typing import TYPE_CHECKING, Any

from .consts import (
    DATA_PATH,
    STOP_WORDS_PATH,
    DEFAULT_SEARCH_LIMIT,
    SCORE_PRECISION,
    GOLDEN_DATA_PATH,
)

if TYPE_CHECKING:
    from .keyword_search import InvertedIndex


def load_movies() -> list[dict]:
    with open(DATA_PATH, "r") as f:
        data = json.load(f)
    return data["movies"]


def load_golden_dataset() -> dict:
    with open(GOLDEN_DATA_PATH, "r") as f:
        return json.load(f)


def load_stop_words() -> str:
    with open(STOP_WORDS_PATH, "r") as f:
        data = f.read()
    return data


def keyword_search(
    query: str, inverted_index: "InvertedIndex", limit: int = DEFAULT_SEARCH_LIMIT
) -> list[dict]:
    results = []
    query_tokens = text_process(query)
    for token in query_tokens:
        idx_ls = inverted_index.get_documents(token)
    if len(idx_ls) > limit:
        idx_ls = idx_ls[:limit]
    for idx in idx_ls:
        doc = inverted_index.doc_map[idx]
        results.append(doc)
    return results


def text_process(s: str) -> list[str]:
    s = s.lower()
    stop_words = load_stop_words()
    stemmer = PorterStemmer()
    translator = str.maketrans("", "", string.punctuation)
    s = s.translate(translator)
    s_ls = [stemmer.stem(w.strip()) for w in s.split() if w not in stop_words]
    return s_ls


def format_search_result(
    doc_id: str, title: str, document: str, score: float, **metadata: Any
) -> dict[str, Any]:
    """Create standardized search result

    Args:
        doc_id: Document ID
        title: Document title
        document: Display text (usually short description)
        score: Relevance/similarity score
        **metadata: Additional metadata to include

    Returns:
        Dictionary representation of search result
    """
    return {
        "id": doc_id,
        "title": title,
        "document": document,
        "score": round(score, SCORE_PRECISION),
        "metadata": metadata if metadata else {},
    }
