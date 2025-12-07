#!/usr/bin/env python3

import argparse
from lib.consts import BM25_K1, BM25_B
from lib.keyword_search import InvertedIndex
from lib.search_utils import keyword_search


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    subparsers.add_parser(
        name="build", help="build the inverted index and save it to disk."
    )
    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    # Standard
    tf_parser = subparsers.add_parser(
        name="tf", help="Get the term frenquecy of a term in a document"
    )
    tf_parser.add_argument("id", type=str, help="Document ID")
    tf_parser.add_argument("term", type=str, help="Search term")
    idf_parser = subparsers.add_parser(name="idf", help="Get IDF number")
    idf_parser.add_argument("term", type=str, help="Search term")
    tf_idf_parser = subparsers.add_parser("tfidf", help="Get tfidf")
    tf_idf_parser.add_argument("id", type=str, help="Document ID")
    tf_idf_parser.add_argument("term", type=str, help="Search term")

    # BM25
    bm25_tf_parser = subparsers.add_parser(
        "bm25tf", help="Get BM25 TF score for a given document ID and term"
    )
    bm25_tf_parser.add_argument("id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument(
        "k1", type=float, nargs="?", default=BM25_K1, help="Tunable BM25 K1 parameter"
    )
    bm25_tf_parser.add_argument(
        "b", type=float, nargs="?", default=BM25_B, help="Tunable BM25 b parameter"
    )
    bm25_idf_parser = subparsers.add_parser(
        "bm25idf", help="Get BM25 IDF score for a given term"
    )
    bm25_idf_parser.add_argument(
        "term", type=str, help="Term to get BM25 IDF score for"
    )
    bm25search_parser = subparsers.add_parser(
        "bm25search", help="Search movies using full BM25 scoring"
    )
    bm25search_parser.add_argument("query", type=str, help="Search query")
    bm25search_parser.add_argument(
        "limit", type=int, nargs="?", default=5, help="The length of result"
    )
    args = parser.parse_args()
    invert_index = InvertedIndex()
    match args.command:
        case "search":
            invert_index.load()
            if not invert_index.doc_map or not invert_index.index:
                print("No index/doc_map found")
                exit(0)
            print("Searching for:", args.query)
            results = keyword_search(args.query, invert_index)
            for res in results:
                print(f"{res['id']}: {res['title']}")

        case "build":
            invert_index.build()
            invert_index.save()
        case "tf":
            invert_index.load()
            tf = invert_index.get_tf(int(args.id), args.term)
            print(tf)
        case "idf":
            invert_index.load()
            idf = invert_index.get_idf(args.term)
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")
        case "tfidf":
            invert_index.load()
            tf_idf = invert_index.get_tfidf(int(args.id), args.term)
            print(
                f"TF-IDF score of '{args.term}' in document '{args.id}': {tf_idf:.2f}"
            )
        case "bm25tf":
            invert_index.load()
            bm25_tf = invert_index.get_bm25_tf(int(args.id), args.term, args.k1)
            print(
                f"BM25 TF score of '{args.term}' in document '{args.id}': {bm25_tf:.2f}"
            )
        case "bm25idf":
            invert_index.load()
            bm25_idf = invert_index.get_bm25_idf(args.term)
            print(f"BM25 IDF score of '{args.term}': {bm25_idf:.2f}")
        case "bm25search":
            invert_index.load()
            results = invert_index.bm25_search(args.query, args.limit)
            for result in results:
                print(
                    f"({result["id"]}): {result["title"]} - Score: {result["score"]:.2f}"
                )
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
