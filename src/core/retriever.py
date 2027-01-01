import os
from dotenv import load_dotenv
from google import genai
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

load_dotenv()

COLLECTION_NAME = "rbi_regulations"
EMBED_MODEL = "gemini-embedding-001"


class HybridRetriever:
    def __init__(self):
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.qdrant = QdrantClient(url="http://localhost:6333")
        self.all_docs = self._load_all_docs()
        tokenized_corpus = [doc["text"].lower().split() for doc in self.all_docs]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _load_all_docs(self) -> list[dict]:
        records, _ = self.qdrant.scroll(
            collection_name=COLLECTION_NAME,
            limit=1000,
            with_payload=True,
            with_vectors=False,
        )
        return [
            {
                "id": str(r.id),
                "text": r.payload["text"],
                "source": r.payload["source"],
                "page": r.payload["page"],
            }
            for r in records
        ]

    def search(self, query: str, top_k: int = 4, rrf_k: int = 60) -> list[dict]:
        # 1. Dense Vector Search (Qdrant)
        embed_res = self.client.models.embed_content(
            model=EMBED_MODEL,
            contents=query,
        )
        query_vector = embed_res.embeddings[0].values
        vector_hits = self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=12,
        ).points

        # 2. Sparse Keyword Search (BM25)
        bm25_scores = self.bm25.get_scores(query.lower().split())
        top_bm25_indices = sorted(
            range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
        )[:12]

        # 3. Reciprocal Rank Fusion (RRF) Scoring
        fused_scores: dict[str, float] = {}
        doc_map: dict[str, dict] = {}

        for rank, hit in enumerate(vector_hits, start=1):
            doc_id = str(hit.id)
            doc_map[doc_id] = {
                "id": doc_id,
                "text": hit.payload["text"],
                "source": hit.payload["source"],
                "page": hit.payload["page"],
            }
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

        for rank, idx in enumerate(top_bm25_indices, start=1):
            doc = self.all_docs[idx]
            doc_id = doc["id"]
            doc_map[doc_id] = doc
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

        ranked_ids = sorted(fused_scores, key=lambda d: fused_scores[d], reverse=True)[:top_k]

        return [
            {
                "text": doc_map[doc_id]["text"],
                "source": doc_map[doc_id]["source"],
                "page": doc_map[doc_id]["page"],
                "score": round(fused_scores[doc_id], 4),
            }
            for doc_id in ranked_ids
        ]


if __name__ == "__main__":
    retriever = HybridRetriever()
    results = retriever.search("What is the cooling-off or look-up period in digital lending?")
    for i, res in enumerate(results, 1):
        print(f"\n[{i}] {res['source']} (Page {res['page']}) | RRF Score: {res['score']}")
        print(res["text"][:220] + "...")
