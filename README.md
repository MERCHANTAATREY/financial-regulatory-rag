# 🏦 Financial & Regulatory Compliance RAG System

![Demo Preview](assets/demo_preview.png)

A production-grade **Retrieval-Augmented Generation (RAG)** system built to answer financial and regulatory compliance questions across Reserve Bank of India (RBI) directives with **page-level citations**, **hybrid search (Vector + BM25 + Reciprocal Rank Fusion)**, and **deterministic hallucination guardrails**.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A[RBI Regulatory PDFs] --> B[PyMuPDF Page Chunker]
    B --> C[Gemini Embeddings]
    C --> D[(Qdrant Vector DB)]
    B --> E[BM25 Keyword Index]
    Q[User Query] --> D & E
    D & E --> F[Reciprocal Rank Fusion]
    F --> G[Top-K Context Chunks]
    G --> H[Gemini 3.5 Flash-Lite + Pydantic Guardrails]
    H --> I[Verified Answer + Page Citations / Refusal]
```

---

## 📊 Automated Evaluation Benchmarks

Evaluated via `evals/run_evals.py` against a multi-document compliance and out-of-scope adversarial test suite (`evals/results.json`):

| Metric | Score | Notes |
| :--- | :--- | :--- |
| **In-Scope Retrieval Hit Rate** | **100.0%** | Hybrid Vector + BM25 RRF consistently surfaces the exact source PDF |
| **Grounding & Guardrail Accuracy** | **85.7%** | Strictly refuses out-of-scope queries (e.g., crypto tax, repo forecasts) |
| **Average End-to-End Latency** | **~1.3s – 2.6s** | Includes embedding, hybrid retrieval, and structured JSON generation |

### Known Limitations & Engineering Trade-Offs
* **Partial Document Extracts:** One KYC benchmark question failed grounding because the indexed KYC document is a 12-page regulatory overview rather than the full 80-page Master Direction—confirming the guardrail refuses to guess when specific clauses are absent.

---

## 🛠️ Tech Stack
* **LLM & Embeddings:** Google Gemini (`gemini-3.5-flash-lite`, `gemini-embedding-001`)
* **Retrieval Engine:** Qdrant (Dense Vector Search) + `rank-bm25` (Sparse Keyword Search) + Reciprocal Rank Fusion (RRF)
* **Guardrails & Schema Enforcement:** Pydantic structured outputs with automatic exponential backoff retry logic
* **Backend & UI:** FastAPI REST API + Streamlit Web Application
* **Infrastructure:** Docker & Docker Compose

---

## 🚀 Quickstart (Local Setup)

```bash
# 1. Clone repository
git clone https://github.com<your-username>/financial-regulatory-rag.git
cd financial-regulatory-rag

# 2. Create virtual environment & install dependencies
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# Add your GEMINI_API_KEY inside .env

# 4. Start Qdrant Vector Database
docker compose up -d

# 5. Ingest PDFs & launch Streamlit UI
python src/core/ingest.py
streamlit run src/ui/app.py
```
