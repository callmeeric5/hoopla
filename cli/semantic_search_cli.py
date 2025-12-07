#!/usr/bin/env python3

import argparse


from lib.search_utils import load_movies
from lib.semantic_search import (
    SemanticSearch,
    ChunkedSemanticSearch,
    verify_model,
    embed_text,
    verify_embeddings,
    embed_query_text,
    chunk_text,
    semantic_chunk,
    search_chunked_command,
    embed_chunks_command
)
from lib.consts import DEFAULT_SEARCH_LIMIT, CHUNK_SIZE


def main():
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Avaliable commands")
    subparsers.add_parser(name="verify", help="Verify the model is loaded")
    embed_parser = subparsers.add_parser(name="embed_text", help="Get input embedding")
    embed_parser.add_argument("text", type=str)
    verify_embed_parser = subparsers.add_parser(
        name="verify_embeddings", help="Verify input embedding"
    )
    embedquery_parser = subparsers.add_parser(
        name="embedquery", help="Embed input embedding"
    )
    embedquery_parser.add_argument("text", type=str)
    search_parser = subparsers.add_parser(name="search", help="Search by text")
    search_parser.add_argument("query", type=str, help="search query")
    search_parser.add_argument(
        "--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="result length"
    )
    chunk_parser = subparsers.add_parser("chunk", help="Make a text in to chunks")
    chunk_parser.add_argument("text", type=str, help="corpus")
    chunk_parser.add_argument(
        "--chunk-size", type=int, default=CHUNK_SIZE, help="chunk size"
    )
    chunk_parser.add_argument(
        "--overlap", type=int, default=0, help="overlap words count"
    )
    semantic_chunk_parser = subparsers.add_parser(
        "semantic_chunk", help="chunck for semantic search"
    )
    semantic_chunk_parser.add_argument("text", type=str, help="search query")
    semantic_chunk_parser.add_argument(
        "--max-chunk-size", type=int, default=4, help="max chunk size"
    )
    semantic_chunk_parser.add_argument(
        "--overlap", type=int, default=0, help="overlap words count"
    )
    subparsers.add_parser(name="embed_chunks", help="embed chunks")
    search_chunked_parser = subparsers.add_parser(
        "search_chunked", help="Search using chunked embeddings"
    )
    search_chunked_parser.add_argument("query", type=str, help="Search query")
    search_chunked_parser.add_argument(
        "--limit", type=int, default=5, help="Number of results to return"
    )

    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()
        case "embed_text":
            embed_text(args.text)
        case "verify_embeddings":
            verify_embeddings()
        case "embedquery":
            embed_query_text(args.text)
        case "search":
            semantic_search = SemanticSearch()
            movies = load_movies()
            semantic_search.load_or_create_embeddings(movies)
            results = semantic_search.search(args.query, args.limit)
            for k, v in enumerate(results, 1):
                print(
                    f"{k}. {v['title']}: (score: {v['score']})\n {v['description']}\n"
                )
        case "chunk":
            chunks = chunk_text(args.text, args.chunk_size, args.overlap)
            print(f"Chunking {len(args.text)} characters")
            for k, chunk in enumerate(chunks, 1):
                print(f"{k}. {chunk}")
        case "semantic_chunk":
            chunks = semantic_chunk(args.text, args.max_chunk_size, args.overlap)
            print(f"Semantically chunking {len(args.text)} characters")
            for k, chunk in enumerate(chunks, 1):
                print(f"{k}. {chunk}")
        case "embed_chunks":

            embeddings = embed_chunks_command()
            print(f"Generated {len(embeddings)} chunked embeddings")
        case "search_chunked":
            result = search_chunked_command(args.query, args.limit)
            print(f"Query: {result['query']}")
            print("Results:")
            for i, res in enumerate(result["results"], 1):
                print(f"\n{i}. {res['title']} (score: {res['score']:.4f})")
                print(f"   {res['document']}...")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
