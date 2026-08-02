"""
pipeline.py

Prefect-orchestrated ingestion pipeline. This automates the full ingestion
process (load articles -> chunk -> build TF-IDF index -> compute embeddings
-> save index) as a Prefect flow made of individually retryable, logged,
observable tasks -- instead of one monolithic script (see build_index.py
for the original, simpler version).

Run with:
    python ingestion/pipeline.py

To see the Prefect UI (flow runs, task status, logs):
    prefect server start
    (then, in another terminal) python ingestion/pipeline.py
    open http://localhost:4200
"""

import glob
import json
import os
import pickle
from pathlib import Path

from openai import OpenAI
from prefect import flow, get_run_logger, task
from sklearn.feature_extraction.text import TfidfVectorizer

client = OpenAI(base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"), api_key="ollama")

CHUNK_SIZE_WORDS = 150
CHUNK_OVERLAP_WORDS = 30
EMBEDDING_MODEL = "nomic-embed-text"

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
OUT_PATH = Path(__file__).parent.parent / "data" / "processed" / "index.pkl"


@task(retries=2, retry_delay_seconds=5)
def load_articles() -> list[dict]:
    logger = get_run_logger()
    articles = []
    for path in glob.glob(str(RAW_DIR / "*.json")):
        with open(path) as f:
            articles.extend(json.load(f))
    logger.info(f"Loaded {len(articles)} articles from {RAW_DIR}")
    return articles


@task
def chunk_articles(articles: list[dict]) -> list[dict]:
    logger = get_run_logger()

    def chunk_text(text, size=CHUNK_SIZE_WORDS, overlap=CHUNK_OVERLAP_WORDS):
        words = text.split()
        chunks, start = [], 0
        while start < len(words):
            chunks.append(" ".join(words[start:start + size]))
            start += size - overlap
        return chunks

    chunks = []
    for article in articles:
        for i, piece in enumerate(chunk_text(article["text"])):
            chunks.append({
                "chunk_id": f"{article['id']}-{i}",
                "article_id": article["id"],
                "title": article["title"],
                "url": article["url"],
                "category": article.get("category", "General"),
                "text": piece,
            })
    logger.info(f"Produced {len(chunks)} chunks from {len(articles)} articles")
    return chunks


@task
def build_tfidf_index(chunks: list[dict]):
    logger = get_run_logger()
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    logger.info(f"Built TF-IDF matrix with shape {matrix.shape}")
    return vectorizer, matrix


@task(retries=2, retry_delay_seconds=10)
def embed_chunks(chunks: list[dict]) -> list[list[float]]:
    logger = get_run_logger()
    texts = [c["text"] for c in chunks]
    embeddings = []
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        resp = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        embeddings.extend([d.embedding for d in resp.data])
        logger.info(f"Embedded {min(i + batch_size, len(texts))}/{len(texts)} chunks")
    return embeddings


@task
def save_index(chunks, vectorizer, tfidf_matrix, embeddings):
    logger = get_run_logger()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "wb") as f:
        pickle.dump({
            "chunks": chunks,
            "tfidf_vectorizer": vectorizer,
            "tfidf_matrix": tfidf_matrix,
            "embeddings": embeddings,
        }, f)
    logger.info(f"Saved index with {len(chunks)} chunks to {OUT_PATH}")


@flow(name="healthbot-ingestion-pipeline", log_prints=True)
def ingestion_pipeline():
    """Automated ingestion pipeline: load -> chunk -> TF-IDF index -> embed -> save."""
    articles = load_articles()
    chunks = chunk_articles(articles)
    vectorizer, tfidf_matrix = build_tfidf_index(chunks)
    embeddings = embed_chunks(chunks)
    save_index(chunks, vectorizer, tfidf_matrix, embeddings)
    print(f"Ingestion pipeline complete: {len(chunks)} chunks indexed.")


if __name__ == "__main__":
    ingestion_pipeline()