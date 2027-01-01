import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types, errors
from pydantic import BaseModel, Field

load_dotenv()

GENERATION_MODEL = "gemini-3.5-flash-lite"


class Citation(BaseModel):
    source: str = Field(description="Exact PDF filename from the provided context")
    page: int = Field(description="Exact page number from the provided context")
    quote: str = Field(description="Short verbatim phrase supporting the answer")


class RAGResponse(BaseModel):
    answer: str = Field(
        description="Clear, accurate answer grounded strictly in the provided context. If the context does not contain the answer, state: 'I cannot answer this based on the provided regulatory documents.'"
    )
    is_grounded: bool = Field(
        description="True ONLY if the answer is directly supported by the provided context; False otherwise."
    )
    confidence: str = Field(description="High, Medium, or Low")
    citations: list[Citation] = Field(
        default_factory=list,
        description="List of exact source documents and page numbers used. Empty if not grounded.",
    )


class CitationGenerator:
    def __init__(self):
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    def _call_with_retry(self, prompt: str, system_instruction: str, max_retries: int = 3):
        for attempt in range(max_retries):
            try:
                return self.client.models.generate_content(
                    model=GENERATION_MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.0,
                        response_mime_type="application/json",
                        response_schema=RAGResponse,
                    ),
                )
            except errors.APIError as e:
                if e.code in (429, 503) and attempt < max_retries - 1:
                    wait_time = 2 ** (attempt + 1)
                    time.sleep(wait_time)
                else:
                    raise

    def generate(self, query: str, retrieved_chunks: list[dict]) -> dict:
        start_time = time.perf_counter()

        if not retrieved_chunks:
            return {
                "answer": "I cannot answer this based on the provided regulatory documents.",
                "is_grounded": False,
                "confidence": "Low",
                "citations": [],
                "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
                "tokens_used": 0,
            }

        formatted_context = "\n\n".join(
            [
                f"[Document: {c['source']} | Page: {c['page']}]\n{c['text']}"
                for c in retrieved_chunks
            ]
        )

        system_instruction = (
            "You are a strict financial regulatory compliance assistant. "
            "Answer the user's question using ONLY the provided regulatory context. "
            "Do NOT use outside knowledge or make assumptions. "
            "If the provided context does not explicitly answer the question, set is_grounded to false, "
            "leave citations empty, and set answer to: "
            "'I cannot answer this based on the provided regulatory documents.'"
        )

        prompt = f"CONTEXT:\n{formatted_context}\n\nUSER QUESTION:\n{query}"
        response = self._call_with_retry(prompt, system_instruction)

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        parsed: RAGResponse = response.parsed
        tokens_used = (
            response.usage_metadata.total_token_count
            if response.usage_metadata
            else 0
        )

        return {
            "answer": parsed.answer,
            "is_grounded": parsed.is_grounded,
            "confidence": parsed.confidence,
            "citations": [c.model_dump() for c in parsed.citations],
            "latency_ms": latency_ms,
            "tokens_used": tokens_used,
        }


if __name__ == "__main__":
    from retriever import HybridRetriever

    retriever = HybridRetriever()
    generator = CitationGenerator()

    # Test 1: In-scope regulatory question
    q1 = "What is the rule regarding automatic increase in credit limit in digital lending?"
    res1 = generator.generate(q1, retriever.search(q1))
    print("\n--- TEST 1 (In-Scope) ---")
    print("Grounded:", res1["is_grounded"], "| Latency:", res1["latency_ms"], "ms")
    print("Answer:", res1["answer"])
    print("Citations:", res1["citations"])

    # Test 2: Out-of-scope question (Testing Hallucination Guardrail)
    q2 = "What is the RBI repo rate forecast for 2028 and Bitcoin tax in India?"
    res2 = generator.generate(q2, retriever.search(q2))
    print("\n--- TEST 2 (Guardrail Refusal) ---")
    print("Grounded:", res2["is_grounded"], "| Latency:", res2["latency_ms"], "ms")
    print("Answer:", res2["answer"])
