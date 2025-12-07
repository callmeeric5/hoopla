import math
from pathlib import Path
import pickle
from collections import Counter
from pydoc import doc
from .consts import (
    DOCMAP_OUT_PATH,
    INDEX_OUT_PATH,
    PROJECT_ROOT,
    TERM_FREQUENCIES_OUT_PATH,
    BM25_K1,
    DOC_LENGTH_OUT_PATH,
    BM25_B,
)
from .search_utils import (
    load_movies,
    text_process,
)


class InvertedIndex:
    def __init__(self) -> None:
        self.index: dict[str, set[int]] = {}  # {"day",{1,2,3}}
        self.doc_map: dict[str, dict] = (
            {}
        )  # {"1", {id:"1", title:"good day", description: "what a good day!"}}
        self.term_frequencies: dict[int, Counter] = {}  # {id, "Counter"}
        self.doc_lengths = {}  # {id, "4"}

    def __add_document(self, doc_id: int, text: str):
        cnt = Counter()
        tokens = text_process(text)
        for token in tokens:
            self.index.setdefault(token, set()).add(doc_id)
            cnt[token] += 1
        self.doc_lengths[doc_id] = len(tokens)
        self.term_frequencies[doc_id] = cnt

    def __get_avg_doc_length(self) -> float:

        if not self.doc_lengths:
            return 0.0
        total = sum(self.doc_lengths.values())
        return float(total) / len(self.doc_lengths)

    def get_documents(self, term: str) -> list:
        res = self.index.get(term.lower(), set())
        res = sorted(list(res))
        return res

    def get_tf(self, doc_id, term) -> int:
        token_ls = text_process(term)
        if len(token_ls) > 1:
            raise Exception("Only one token")
        return self.term_frequencies.get(doc_id, {}).get(token_ls[0], 0)

    def get_idf(self, term: str) -> float:
        token_ls = text_process(term)

        if len(token_ls) > 1:
            raise Exception("Only one token")
        doc_count = len(self.doc_map)
        term_doc_count = len(self.index.get(token_ls[0], set()))
        return math.log((doc_count + 1) / (term_doc_count + 1))

    def get_tfidf(self, doc_id, term):
        tf = self.get_tf(doc_id, term)
        idf = self.get_idf(term)

        return tf * idf

    def get_bm25_tf(self, doc_id, term, k1=BM25_K1, b=BM25_B) -> float:
        tf = self.get_tf(doc_id, term)

        # Length normalization factor
        doc_length = self.doc_lengths.get(doc_id, 0.0)
        avg_doc_length = self.__get_avg_doc_length()
        if avg_doc_length > 0:
            length_norm = 1 - b + b * (doc_length / avg_doc_length)
        else:
            length_norm = 1
        # (tf * (k1 + 1)) / (tf + k1)
        bm25_tf = (tf * (k1 + 1)) / (tf + k1 * length_norm)

        return bm25_tf

    def get_bm25_idf(self, term: str) -> float:
        token_ls = text_process(term)

        if len(token_ls) > 1:
            raise Exception("Only one token")
        doc_count = len(self.doc_map)
        term_doc_count = len(self.index.get(token_ls[0], set()))
        return math.log(
            (doc_count - term_doc_count + 0.5) / (term_doc_count + 0.5) + 1.0
        )

    def get_bm25_tfidf(self, doc_id, term):
        bm_tf = self.get_bm25_tf(doc_id, term)
        bm_idf = self.get_bm25_idf(term)
        return bm_tf * bm_idf

    def bm25_search(self, query, limit):
        token_ls = text_process(query)
        score_dict = {}

        for doc_id in self.doc_map:
            score = 0.0
            for token in token_ls:
                score += self.get_bm25_tfidf(doc_id, token)
            score_dict[doc_id] = score
        score_dict = sorted(score_dict.items(), key=lambda x: x[1], reverse=True)
        results = []
        for doc_id, score in score_dict[:limit]:
            doc = self.doc_map[doc_id]
            formatted_result = {
                "id": doc["id"],
                "title": doc["title"],
                "document": doc["description"],
                "score": round(score, 3),
            }

            results.append(formatted_result)

        return results

    def load(self):
        if not Path(DOCMAP_OUT_PATH).exists() or not Path(INDEX_OUT_PATH).exists():
            print("Files are not exsists")
            exit(0)
        with open(DOCMAP_OUT_PATH, "rb") as f:
            self.doc_map = pickle.load(f)

        with open(INDEX_OUT_PATH, "rb") as f:
            self.index = pickle.load(f)
        with open(TERM_FREQUENCIES_OUT_PATH, "rb") as f:
            self.term_frequencies = pickle.load(f)
        with open(DOC_LENGTH_OUT_PATH, "rb") as f:
            self.doc_lengths = pickle.load(f)

    def build(self):
        movies = load_movies()
        for movie in movies:
            self.doc_map[movie["id"]] = movie
            self.__add_document(movie["id"], f"{movie['title']} {movie['description']}")

    def save(self):
        p = Path(PROJECT_ROOT) / "cache"
        p.mkdir(exist_ok=True)

        with open(DOCMAP_OUT_PATH, "wb") as f:
            pickle.dump(self.doc_map, f)

        with open(INDEX_OUT_PATH, "wb") as f:
            pickle.dump(self.index, f)
        with open(TERM_FREQUENCIES_OUT_PATH, "wb") as f:
            pickle.dump(self.term_frequencies, f)
        with open(DOC_LENGTH_OUT_PATH, "wb") as f:
            pickle.dump(self.doc_lengths, f)
