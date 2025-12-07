import os

DEFAULT_SEARCH_LIMIT = 5
BM25_K1 = 1.5
BM25_B = 0.75
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "movies.json")
GOLDEN_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "golden_dataset.json")
STOP_WORDS_PATH = os.path.join(PROJECT_ROOT, "data", "stopwords.txt")
INDEX_OUT_PATH = os.path.join(PROJECT_ROOT, "", "cache/index.pkl")
DOCMAP_OUT_PATH = os.path.join(PROJECT_ROOT, "", "cache/docmap.pkl")
TERM_FREQUENCIES_OUT_PATH = os.path.join(PROJECT_ROOT, "", "cache/term_frequencies.pkl")
DOC_LENGTH_OUT_PATH = os.path.join(PROJECT_ROOT, "", "cache/doc_lengths.pkl")
EMVEDDINGS_OUT_PATH = os.path.join(PROJECT_ROOT, "", "cache/movie_embeddings.npy")
CHUNK_SIZE = 200
CHUNK_EMVEDDINGS_OUT_PATH = os.path.join(PROJECT_ROOT, "", "cache/chunk_embeddings.npy")
CHUNK_META_OUT_PATH = os.path.join(PROJECT_ROOT, "", "cache/chunk_metadata.json")
SCORE_PRECISION = 3
ALPHA = 0.5
RRF_K = 60
SEARCH_MULTIPLIER = 5
