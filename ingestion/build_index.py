"""
build_index.py

Takes raw articles (data/raw/*.json), splits them into chunks, computes
OpenAI embeddings for each chunk, and saves everything needed for retrieval
into data/processed/index.pkl.

This gives us TWO retrieval mechanisms over the same chunks, which we'll
compare in evaluation/evaluate_retrieval.py:
  1. Keyword search   -> TF-IDF (sklearn)
  2. Vector search    -> OpenAI embeddings + cosine similarity
  3. Hybrid           -> weighted combination of both (best practice point)

Usage:
    python ingestion/build_index.py
"""

import glob
import json
import os
import pickle
from pathlib import Path

from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

CHUNK_SIZE_WORDS = 150
CHUNK_OVERLAP_WORDS = 30
EMBEDDING_MODEL = "nomic-embed-text"

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
OUT_PATH = Path(__file__).parent.parent / "data" / "processed" / "index.pkl"


def load_articles() -> list[dict]:
    articles = []
    for path in glob.glob(str(RAW_DIR / "*.json")):
        with open(path) as f:
            articles.extend(json.load(f))
    return articles


def chunk_text(text: str, size=CHUNK_SIZE_WORDS, overlap=CHUNK_OVERLAP_WORDS) -> list[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + size
        chunks.append(" ".join(words[start:end]))
        start += size - overlap
    return chunks


def build_chunks(articles: list[dict]) -> list[dict]:
    chunks = []
    for article in articles:
        pieces = chunk_text(article["text"])
        for i, piece in enumerate(pieces):
            chunks.append({
                "chunk_id": f"{article['id']}-{i}",
                "article_id": article["id"],
                "title": article["title"],
                "url": article["url"],
                "category": article.get("category", "General"),
                "text": piece,
            })
    return chunks


def embed_chunks(chunks: list[dict]) -> list[list[float]]:
    texts = [c["text"] for c in chunks]
    embeddings = []
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        resp = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        embeddings.extend([d.embedding for d in resp.data])
        print(f"  Embedded {min(i + batch_size, len(texts))}/{len(texts)} chunks")
    return embeddings


def main():
    print("Loading articles...")
    articles = load_articles()
    print(f"  Found {len(articles)} articles")

    print("Chunking...")
    chunks = build_chunks(articles)
    print(f"  Produced {len(chunks)} chunks")

    print("Building TF-IDF index (keyword search)...")
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform([c["text"] for c in chunks])

    print("Computing embeddings via Ollama (make sure `ollama serve` is running)...")
    embeddings = embed_chunks(chunks)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "wb") as f:
        pickle.dump({
            "chunks": chunks,
            "tfidf_vectorizer": vectorizer,
            "tfidf_matrix": tfidf_matrix,
            "embeddings": embeddings,
        }, f)

    print(f"\nSaved index with {len(chunks)} chunks to {OUT_PATH}")


if __name__ == "__main__":
    main()
