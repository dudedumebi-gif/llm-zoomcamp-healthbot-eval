"""
rag.py

Core RAG logic: retrieval (keyword / vector / hybrid) + prompt building +
LLM generation. Used by both the Streamlit app and the evaluation scripts,
so we only have one place to change if the logic evolves.
"""

import os
import pickle
from pathlib import Path

import numpy as np
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity

client = OpenAI(base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"), api_key="ollama")

INDEX_PATH = Path(__file__).parent.parent / "data" / "processed" / "index.pkl"
EMBEDDING_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"

_index_cache = None


def load_index():
    global _index_cache
    if _index_cache is None:
        with open(INDEX_PATH, "rb") as f:
            _index_cache = pickle.load(f)
    return _index_cache


def embed_query(query: str) -> list[float]:
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=[query])
    return resp.data[0].embedding


def search_keyword(query: str, top_k: int = 5) -> list[dict]:
    idx = load_index()
    query_vec = idx["tfidf_vectorizer"].transform([query])
    scores = cosine_similarity(query_vec, idx["tfidf_matrix"]).flatten()
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [{**idx["chunks"][i], "score": float(scores[i])} for i in top_indices]


def search_vector(query: str, top_k: int = 5) -> list[dict]:
    idx = load_index()
    query_emb = np.array(embed_query(query)).reshape(1, -1)
    doc_embs = np.array(idx["embeddings"])
    scores = cosine_similarity(query_emb, doc_embs).flatten()
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [{**idx["chunks"][i], "score": float(scores[i])} for i in top_indices]


def search_hybrid(query: str, top_k: int = 5, alpha: float = 0.5) -> list[dict]:
    """
    alpha weights vector score vs keyword score.
    alpha=1.0 -> pure vector, alpha=0.0 -> pure keyword.
    Both score sets are min-max normalized before combining so they're
    on a comparable scale.
    """
    idx = load_index()

    query_vec_kw = idx["tfidf_vectorizer"].transform([query])
    kw_scores = cosine_similarity(query_vec_kw, idx["tfidf_matrix"]).flatten()

    query_emb = np.array(embed_query(query)).reshape(1, -1)
    doc_embs = np.array(idx["embeddings"])
    vec_scores = cosine_similarity(query_emb, doc_embs).flatten()

    def normalize(arr):
        if arr.max() == arr.min():
            return np.zeros_like(arr)
        return (arr - arr.min()) / (arr.max() - arr.min())

    combined = alpha * normalize(vec_scores) + (1 - alpha) * normalize(kw_scores)
    top_indices = np.argsort(combined)[::-1][:top_k]
    return [{**idx["chunks"][i], "score": float(combined[i])} for i in top_indices]


RETRIEVERS = {
    "keyword": search_keyword,
    "vector": search_vector,
    "hybrid": search_hybrid,
}


def build_prompt(query: str, chunks: list[dict], style: str = "default") -> str:
    context = "\n\n".join(
        f"[Source: {c['title']}]\n{c['text']}" for c in chunks
    )

    if style == "default":
        return f"""You are a helpful health information assistant. Answer the QUESTION
using only the facts from the CONTEXT below. If the context doesn't contain
enough information to answer, say so honestly instead of guessing.

Always remind the user that this is general information, not medical advice,
and that they should consult a healthcare professional for personal concerns.

CONTEXT:
{context}

QUESTION: {query}

ANSWER:"""

    elif style == "concise":
        return f"""Answer the QUESTION in 2-3 short sentences using only the CONTEXT.
Add a brief note that this isn't medical advice.

CONTEXT:
{context}

QUESTION: {query}

ANSWER:"""

    elif style == "cited":
        return f"""Answer the QUESTION using only the CONTEXT below. After each claim,
cite which source it came from in brackets, e.g. [Source: Article Title].
Remind the user this is general information, not medical advice.

CONTEXT:
{context}

QUESTION: {query}

ANSWER:"""

    else:
        raise ValueError(f"Unknown prompt style: {style}")


def generate_answer(query: str, chunks: list[dict], style: str = "default") -> str:
    prompt = build_prompt(query, chunks, style=style)
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content


def rewrite_query(query: str) -> str:
    """
    Best-practice: query rewriting. Uses the LLM to turn a possibly vague or
    typo-ridden user question into a clearer, more explicit search query
    before retrieval, which can improve recall for short or ambiguous inputs.
    """
    prompt = f"""Rewrite the following user question into a clearer, more explicit
search query for retrieving relevant health articles. Keep it a single question,
fix typos, expand abbreviations, and make implicit intent explicit. Do not answer
the question, only rewrite it. Return ONLY the rewritten query, nothing else.

USER QUESTION: {query}

REWRITTEN QUERY:"""
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return resp.choices[0].message.content.strip().strip('"')


def rerank_chunks(query: str, chunks: list[dict], top_k: int) -> list[dict]:
    """
    Best-practice: document re-ranking. Uses the LLM as a relevance judge to
    score each retrieved candidate against the original question, then keeps
    only the top_k highest-scoring chunks.
    """
    scored = []
    for c in chunks:
        prompt = f"""On a scale of 0 to 10, how relevant is this passage to answering
the question below? Respond with ONLY a single number, nothing else.

QUESTION: {query}

PASSAGE: {c['text']}

RELEVANCE SCORE (0-10):"""
        resp = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        try:
            score = float(resp.choices[0].message.content.strip().split()[0])
        except (ValueError, IndexError):
            score = 0.0
        scored.append({**c, "rerank_score": score})
    scored.sort(key=lambda x: x["rerank_score"], reverse=True)
    return scored[:top_k]


def answer_question(query: str, retriever: str = "vector", prompt_style: str = "concise",
                     top_k: int = 5, use_query_rewriting: bool = False,
                     use_reranking: bool = False) -> dict:
    """Full RAG pipeline: (optional rewrite) -> retrieve -> (optional rerank) -> prompt -> generate."""
    search_query = rewrite_query(query) if use_query_rewriting else query

    retrieve_fn = RETRIEVERS[retriever]
    fetch_k = top_k * 3 if use_reranking else top_k
    chunks = retrieve_fn(search_query, top_k=fetch_k)

    if use_reranking:
        chunks = rerank_chunks(query, chunks, top_k=top_k)

    answer = generate_answer(query, chunks, style=prompt_style)
    return {
        "answer": answer,
        "sources": [{"title": c["title"], "url": c["url"]} for c in chunks],
        "chunks_used": chunks,
        "search_query_used": search_query,
    }