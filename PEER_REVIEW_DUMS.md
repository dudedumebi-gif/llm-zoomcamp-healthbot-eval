# Peer Review — DataTalksClub LLM Zoomcamp Project

Original repository: `BenardMacoutMatur/llm-zoomcamp-healthbot`

Reviewed commit: `fb024b82fad549e18b29eff64fde039158c027fb`

## Summary

This is a solid end-to-end RAG project with a clear health-information use case, multiple retrieval and prompt approaches, a Streamlit interface, feedback monitoring, and an automated Prefect ingestion flow. I reviewed the implementation and committed evaluation artifacts against the DataTalksClub LLM Zoomcamp project rubric.

## Rubric scoring

| Criterion | Score | Review |
|---|---:|---|
| Problem description | **2/2** | The README clearly explains the problem, target use case, example questions, dataset scope, and medical-advice disclaimer. |
| Retrieval flow | **2/2** | The application retrieves from a local knowledge base and sends grounded context to a local LLM via Ollama. |
| Retrieval evaluation | **2/2** | Keyword, vector, and hybrid retrieval are evaluated with hit rate and MRR; vector search wins (MRR ≈ 0.956) and is used as the app default. |
| LLM evaluation | **2/2** | Three prompt styles are compared with an LLM-as-a-judge; `concise` scores highest on relevance and is used as the default. |
| Interface | **2/2** | A polished Streamlit chat UI is provided with sources, retrieval/prompt controls, and feedback buttons. |
| Ingestion pipeline | **2/2** | `ingestion/pipeline.py` implements an automated Prefect flow for loading, chunking, indexing, embedding, and saving the knowledge base. |
| Monitoring | **2/2** | User feedback is collected and the monitoring dashboard contains six charts plus headline metrics and recent-conversation detail. |
| Containerization | **1/2** | The app and monitoring services are in Docker Compose, but Ollama remains a required host-side dependency and the index must be built outside Compose before startup. |
| Reproducibility | **2/2** | Seed data is included, setup/run instructions are clear, no paid API key is required, and dependency versions have explicit minimum constraints. |

**Core rubric: 17/18**

## Best-practice points

- Hybrid search: **+1** — keyword and vector scores are normalized and combined, and hybrid is included in retrieval evaluation.
- Document re-ranking: **+1** — optional LLM-based candidate re-ranking is implemented and exposed in the UI.
- User query rewriting: **+1** — optional LLM query rewriting is implemented and exposed in the UI.

**Best practices: 3/3**

## Bonus

- Cloud deployment: **0/2** — no cloud deployment is documented in the reviewed commit.
- Additional bonus: **0/3** — no extra points added beyond the rubric and best-practice items.

# Total: **20/26**

## What stood out positively

1. **The project is easy to understand.** The README explains the problem, architecture, evaluation, setup, monitoring, and project structure clearly.
2. **Evaluation changes the shipped defaults.** Vector retrieval and the concise answer style were selected from measured comparisons rather than chosen arbitrarily.
3. **Good local-first design.** Ollama keeps generation and embeddings local and avoids paid API dependencies.
4. **Monitoring meets the full rubric.** Feedback capture is connected to a six-chart dashboard over actual usage data.
5. **The latest code improves ingestion beyond the README description.** The Prefect flow provides task-level retries, logging, and orchestration.

## Suggested improvements

1. **Fix the LLM faithfulness evaluation methodology.** `evaluation/evaluate_llm.py` asks the judge whether the answer contains “factual, plausible health information,” but it does not provide the retrieved context or reference passage to the judge. This means the reported 5.00 faithfulness score is really measuring plausibility, not whether the answer is faithful to the supplied evidence. Pass the retrieved/reference context into the judge prompt and explicitly ask whether each claim is supported by it.
2. **Evaluate prompt styles using the winning retrieval configuration.** The retrieval experiment selects `vector` as the winner, but `evaluate_llm.py` calls `answer_question(..., retriever="hybrid")`. Running generation evaluation on the production/winning retriever would make the end-to-end model-selection logic more consistent.
3. **Update the README to reflect the Prefect ingestion pipeline.** The latest code contains `ingestion/pipeline.py`, but the evaluation-criteria mapping and future-improvements section still describe ingestion as semi-automated and suggest upgrading to Prefect as future work.
4. **Make Docker Compose truly self-contained if targeting full containerization credit.** Adding Ollama as a Compose service (and optionally automating index creation/startup) would remove the current host prerequisite and make `docker compose up --build` a complete one-command path.
5. **Consider exact dependency locking.** `requirements.txt` uses lower-bound constraints (`>=`). A lockfile or exact tested versions would make future reproductions more deterministic.

Overall, this is a well-structured project that satisfies nearly all core requirements. The main opportunity is to tighten the evaluation methodology and align the documentation with the latest implementation.
