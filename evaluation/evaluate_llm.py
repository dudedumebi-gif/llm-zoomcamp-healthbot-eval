"""
evaluate_llm.py

Compares different prompt styles (default / concise / cited) using an
LLM-as-a-judge approach: a separate call scores each generated answer
for relevance and faithfulness to the retrieved context.

Usage:
    python evaluation/evaluate_llm.py
"""

import json
import sys
from pathlib import Path

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))

from rag import answer_question  # noqa: E402

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

GROUND_TRUTH_PATH = Path(__file__).parent / "ground_truth.json"
PROMPT_STYLES = ["default", "concise", "cited"]
SAMPLE_SIZE = 15  # keep this small to control API cost; raise for a more thorough eval

JUDGE_PROMPT = """You are evaluating the quality of an AI health assistant's answer.

QUESTION: {question}

ANSWER: {answer}

Rate the answer on two dimensions, each from 1 (poor) to 5 (excellent):
- RELEVANCE: Does the answer directly address the question?
- FAITHFULNESS: Does the answer seem grounded in factual, plausible health
  information (not fabricated or nonsensical)?

Respond ONLY with a JSON object like: {{"relevance": 4, "faithfulness": 5}}
"""


def judge_answer(question: str, answer: str) -> dict:
    resp = client.chat.completions.create(
        model="llama3.2",
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(question=question, answer=answer)}],
        temperature=0,
    )
    content = resp.choices[0].message.content.strip()
    content = content.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(content)


def main():
    if not GROUND_TRUTH_PATH.exists():
        print("Ground truth not found. Run generate_ground_truth.py first.")
        return

    with open(GROUND_TRUTH_PATH) as f:
        ground_truth = json.load(f)[:SAMPLE_SIZE]

    results = {style: {"relevance": [], "faithfulness": []} for style in PROMPT_STYLES}

    for i, item in enumerate(ground_truth, 1):
        question = item["question"]
        print(f"[{i}/{len(ground_truth)}] {question}")
        for style in PROMPT_STYLES:
            result = answer_question(question, retriever="hybrid", prompt_style=style)
            scores = judge_answer(question, result["answer"])
            results[style]["relevance"].append(scores["relevance"])
            results[style]["faithfulness"].append(scores["faithfulness"])

    print("\n" + "=" * 55)
    print(f"{'Prompt style':<15} {'Avg Relevance':<16} {'Avg Faithfulness':<16}")
    print("=" * 55)
    summary = {}
    for style in PROMPT_STYLES:
        avg_rel = sum(results[style]["relevance"]) / len(results[style]["relevance"])
        avg_faith = sum(results[style]["faithfulness"]) / len(results[style]["faithfulness"])
        summary[style] = {"avg_relevance": avg_rel, "avg_faithfulness": avg_faith}
        print(f"{style:<15} {avg_rel:<16.2f} {avg_faith:<16.2f}")

    best = max(summary, key=lambda s: summary[s]["avg_relevance"] + summary[s]["avg_faithfulness"])
    print(f"\nBest prompt style: {best}")

    with open(Path(__file__).parent / "llm_eval_results.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
