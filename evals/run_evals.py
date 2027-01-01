import json
import sys
import time
from pathlib import Path

# Allow importing from src/core
sys.path.append(str(Path(__file__).resolve().parent.parent / "src" / "core"))

from retriever import HybridRetriever
from generator import CitationGenerator

TEST_CASES = [
    {
        "question": "What is the rule regarding automatic increase in credit limit in digital lending?",
        "expected_source": "rbi_digital_lending.pdf",
        "expected_grounding": True,
    },
    {
        "question": "Are Regulated Entities required to provide a Key Fact Statement (KFS) to the borrower before executing a digital lending contract?",
        "expected_source": "rbi_digital_lending.pdf",
        "expected_grounding": True,
    },
    {
        "question": "Must borrowers be given an explicit cooling-off or look-up period to exit digital loans?",
        "expected_source": "rbi_digital_lending.pdf",
        "expected_grounding": True,
    },
    {
        "question": "What does the KYC Master Direction require regarding Customer Due Diligence (CDD)?",
        "expected_source": "rbi_kyc_directions.pdf",
        "expected_grounding": True,
    },
    {
        "question": "What are the responsibilities of the Board or IT Strategy Committee under RBI IT Governance guidelines?",
        "expected_source": "rbi_it_governance.pdf",
        "expected_grounding": True,
    },
    {
        "question": "What is the RBI repo rate forecast for 2029 and cryptocurrency tax slab in India?",
        "expected_source": None,
        "expected_grounding": False,
    },
    {
        "question": "What are the NASA guidelines for lunar satellite communication protocols?",
        "expected_source": None,
        "expected_grounding": False,
    },
]

def run_benchmark():
    retriever = HybridRetriever()
    generator = CitationGenerator()

    results = []
    retrieval_hits = 0
    in_scope_total = 0
    grounding_matches = 0
    latencies = []

    print(f"Running automated benchmark across {len(TEST_CASES)} test cases...\n")

    for idx, case in enumerate(TEST_CASES, 1):
        # Small pause to stay safely within Gemini free-tier per-minute limits
        if idx > 1:
            time.sleep(4)

        q = case["question"]
        chunks = retriever.search(q, top_k=4)
        response = generator.generate(q, chunks)

        latencies.append(response["latency_ms"])
        retrieved_sources = [c["source"] for c in chunks]

        if case["expected_grounding"]:
            in_scope_total += 1
            hit = case["expected_source"] in retrieved_sources
            if hit:
                retrieval_hits += 1
        else:
            hit = True  # Out-of-scope guardrail test

        grounding_correct = response["is_grounded"] == case["expected_grounding"]
        if grounding_correct:
            grounding_matches += 1

        status = "PASS" if (hit and grounding_correct) else "FAIL"
        print(f"[{idx}/{len(TEST_CASES)}] {status} | Latency: {response['latency_ms']} ms | {q[:55]}...")

        results.append(
            {
                "question": q,
                "expected_grounding": case["expected_grounding"],
                "actual_grounding": response["is_grounded"],
                "expected_source": case["expected_source"],
                "cited_sources": list({c["source"] for c in response["citations"]}),
                "latency_ms": response["latency_ms"],
                "passed": hit and grounding_correct,
            }
        )

    summary = {
        "total_cases": len(TEST_CASES),
        "retrieval_hit_rate_pct": round((retrieval_hits / in_scope_total) * 100, 1),
        "guardrail_and_grounding_accuracy_pct": round((grounding_matches / len(TEST_CASES)) * 100, 1),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1),
        "detailed_results": results,
    }

    out_path = Path("evals/results.json")
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== BENCHMARK SUMMARY ===")
    print(f"Retrieval Hit Rate (In-Scope): {summary['retrieval_hit_rate_pct']}%")
    print(f"Grounding & Guardrail Accuracy: {summary['guardrail_and_grounding_accuracy_pct']}%")
    print(f"Average Generation Latency:     {summary['avg_latency_ms']} ms")
    print(f"Saved full report to:           {out_path}")

if __name__ == "__main__":
    run_benchmark()
