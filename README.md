# Hoopla

A comprehensive retrieval-augmented generation (RAG) search engine implementing multiple search methodologies including keyword search (BM25), semantic search, hybrid search, and multimodal search capabilities.

## Features

- **Keyword Search**: Inverted index with BM25 ranking algorithm for traditional text-based search
- **Semantic Search**: Vector-based search using sentence transformers for semantic understanding
- **Hybrid Search**: Combines keyword and semantic search using weighted scoring or Reciprocal Rank Fusion (RRF)
- **Multimodal Search**: Search documents using images with multimodal embeddings
- **Query Enhancement**: Improve search queries with spell checking, rewriting, and expansion
- **Reranking**: Multiple reranking methods including individual scoring, batch ranking, and cross-encoder models
- **Retrieval Augmented Generation**: Generate answers using search results as context with citation support

## Installation

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
# Clone the repository
git clone https://github.com/callmeeric5/hoopla.git
cd hoopla

# Install dependencies
uv sync
```

## Requirements

- Python >= 3.12
- Dependencies (automatically managed by uv):
  - nltk
  - numpy
  - pillow
  - python-dotenv
  - sentence-transformers

## Usage

### Keyword Search

Build an inverted index and search using BM25 algorithm:

```bash
# Build the index
python cli/keyword_search_cli.py build

# Search for movies
python cli/keyword_search_cli.py search "action adventure"

# Get BM25 scores
python cli/keyword_search_cli.py bm25search "superhero" 10

# Calculate TF-IDF scores
python cli/keyword_search_cli.py tfidf <doc_id> <term>
```

### Semantic Search

Search using semantic embeddings:

```bash
# Verify model is loaded
python cli/semantic_search_cli.py verify

# Search semantically
python cli/semantic_search_cli.py search "romantic comedy" --limit 5

# Embed and search with chunks
python cli/semantic_search_cli.py embed_chunks
python cli/semantic_search_cli.py search_chunked "mystery thriller" --limit 5
```

### Hybrid Search

Combine keyword and semantic search for better results:

```bash
# Weighted hybrid search (alpha controls BM25 vs semantic weight)
python cli/hybrid_search_cli.py weighted-search "science fiction" --alpha 0.5 --limit 5

# Reciprocal Rank Fusion search
python cli/hybrid_search_cli.py rrf-search "adventure movie" -k 60 --limit 5

# With query enhancement
python cli/hybrid_search_cli.py rrf-search "aventure film" --enhance spell --limit 5

# With reranking
python cli/hybrid_search_cli.py rrf-search "thriller" --rerank-method cross_encoder --limit 5
```

### Multimodal Search

Search using images:

```bash
# Verify image embedding
python cli/multimodal_search_cli.py verify_image_embedding path/to/image.jpg

# Search with an image
python cli/multimodal_search_cli.py image_search path/to/image.jpg
```

### Retrieval Augmented Generation

Generate answers using retrieved context:

```bash
# RAG: Search and generate answer
python cli/augmented_generation_cli.py rag "What are the best action movies?"

# Multi-document summarization
python cli/augmented_generation_cli.py summarize "sci-fi movies" --limit 5

# Generate answer with citations
python cli/augmented_generation_cli.py citations "What movies are about time travel?"
```

## Project Structure

```
hoopla/
├── cli/                          # Command-line interfaces
│   ├── lib/                      # Core library modules
│   │   ├── keyword_search.py     # Inverted index and BM25
│   │   ├── semantic_search.py    # Semantic search with embeddings
│   │   ├── hybrid_search.py      # Hybrid search methods
│   │   ├── multimodal_search.py  # Multimodal search
│   │   ├── augmented_generation.py # RAG capabilities
│   │   ├── query_enhancement.py  # Query improvement
│   │   ├── rerank_method.py      # Result reranking
│   │   ├── evaluation.py         # LLM-based evaluation
│   │   └── search_utils.py       # Shared utilities
│   ├── keyword_search_cli.py
│   ├── semantic_search_cli.py
│   ├── hybrid_search_cli.py
│   ├── multimodal_search_cli.py
│   └── augmented_generation_cli.py
├── data/                         # Data files
│   ├── movies.json              # Movie dataset
│   ├── golden_dataset.json      # Evaluation dataset
│   └── stopwords.txt            # Stopwords list
├── cache/                       # Cached embeddings and indexes
├── main.py                      # Entry point
└── pyproject.toml              # Project configuration
```

## Configuration

Create a `.env` file in the project root for API keys and configuration:

```bash
# Add your API keys here
OPENAI_API_KEY=your_key_here
```

## Search Methods Explained

### BM25 (Best Match 25)
A ranking function used for keyword search that considers term frequency, document length, and document frequency.

### Semantic Search
Uses neural network-based embeddings to understand the meaning of queries and documents, enabling conceptual matching beyond exact keywords.

### Reciprocal Rank Fusion (RRF)
Combines rankings from multiple search methods by computing reciprocal ranks, creating a unified ranking that leverages strengths of different approaches.

### Query Enhancement
- **Spell Checking**: Corrects typos in queries
- **Rewriting**: Reformulates queries for better results
- **Expansion**: Adds related terms to broaden search

### Reranking Methods
- **Individual Scoring**: Scores each result independently
- **Batch Ranking**: Ranks results relative to each other
- **Cross-Encoder**: Uses transformer models for precise relevance scoring

## Development

```bash
# Run the main application
python main.py

# Run tests (if available)
uv run pytest

# Format code
uv run black .
```

## Contributing

Contributions are welcome! Please feel free to submit issues and pull requests.
