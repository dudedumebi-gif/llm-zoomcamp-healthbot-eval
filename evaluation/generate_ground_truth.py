"""
generate_ground_truth.py

Generates evaluation questions for retrieval/LLM evaluation by asking an
LLM to produce plausible user questions for each chunk in our knowledge
base. This gives us (question -> known correct chunk) pairs so we can
measure whether retrieval actually finds the right chunk.

Usage:
    python evaluation/generate_ground_truth.py
"""

import json
import pickle
import sys
from pathlib import Path

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
INDEX_PATH = Path(__file__).parent.parent / "data" / "processed" / "index.pkl"
OUT_PATH = Path(__file__).parent / "ground_truth.json"

PROMPT_TEMPLATE = """You are helping build a test set for a health Q&A system.
Given the article excerpt below, write exactly 3 short, natural questions
a curious reader might ask that would be answered by this excerpt.
Return ONLY a JSON array of 3 strings, nothing else.

EXCERPT:
{text}
"""


def generate_questions_for_chunk(text: str) -> list[str]:
    resp = client.chat.completions.create(
        model="llama3.2",
        messages=[{"role": "user", "content": PROMPT_TEMPLATE.format(text=text)}],
        temperature=0.7,
    )
    content = resp.choices[0].message.content.strip()
    content = content.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(content)


def main():
    with open(INDEX_PATH, "rb") as f:
        index = pickle.load(f)

    ground_truth = []
    chunks = index["chunks"]
    for i, chunk in enumerate(chunks, 1):
        print(f"[{i}/{len(chunks)}] Generating questions for chunk {chunk['chunk_id']}")
        try:
            questions = generate_questions_for_chunk(chunk["text"])
            for q in questions:
                ground_truth.append({
                    "question": q,
                    "chunk_id": chunk["chunk_id"],
                    "article_id": chunk["article_id"],
                })
        except Exception as e:
            print(f"  ERROR: {e}")

    with open(OUT_PATH, "w") as f:
        json.dump(ground_truth, f, indent=2)

    print(f"\nSaved {len(ground_truth)} ground truth Q&A pairs to {OUT_PATH}")


if __name__ == "__main__":
    main()
