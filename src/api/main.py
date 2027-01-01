import sys
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.append(str(Path(__file__).resolve().parent.parent / "core"))

from retriever import HybridRetriever
from generator import CitationGenerator

app = FastAPI(
    title="RBI Regulatory Compliance RAG API",
    description="Hybrid Search (Qdrant + BM25 RRF) with Strict Gemini Citation Guardrails",
    version="1.0.0",
)

retriever = HybridRetriever()
generator = CitationGenerator()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Regulatory compliance question")
    top_k: int = Field(default=4, ge=1, le=8, description="Number of chunks to retrieve")


@app.get("/health")
def health_check():
    return {"status": "healthy", "indexed_chunks": len(retriever.all_docs)}


@app.post("/ask")
def ask_regulation(req: QueryRequest):
    try:
        chunks = retriever.search(req.question, top_k=req.top_k)
        result = generator.generate(req.question, chunks)
        return {
            "question": req.question,
            "answer": result["answer"],
            "is_grounded": result["is_grounded"],
            "confidence": result["confidence"],
            "citations": result["citations"],
            "retrieved_context": chunks,
            "metrics": {
                "latency_ms": result["latency_ms"],
                "tokens_used": result["tokens_used"],
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
