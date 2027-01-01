import os
import time
import uuid
import pymupdf
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

load_dotenv()

DATA_DIR = Path("data")
COLLECTION_NAME = "rbi_regulations"
EMBED_MODEL = "gemini-embedding-001"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def extract_and_chunk_pdfs(data_dir: Path) -> list[dict]:
    chunks = []
    for pdf_path in sorted(data_dir.glob("*.pdf")):
        doc = pymupdf.open(pdf_path)
        for page_num in range(len(doc)):
            text = doc[page_num].get_text("text").strip()
            if not text:
                continue
            start = 0
            while start < len(text):
                end = start + CHUNK_SIZE
                chunk_text = text[start:end].strip()
                if len(chunk_text) > 80:
                    chunks.append(
                        {
                            "id": str(uuid.uuid4()),
                            "text": chunk_text,
                            "source": pdf_path.name,
                            "page": page_num + 1,
                        }
                    )
                start += CHUNK_SIZE - CHUNK_OVERLAP
        print(f"Parsed {pdf_path.name} ({len(doc)} pages)")
    return chunks


def ingest_documents():
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    qdrant = QdrantClient(url="http://localhost:6333")

    chunks = extract_and_chunk_pdfs(DATA_DIR)
    if not chunks:
        print("No text extracted. Check that PDFs are inside the data/ folder.")
        return

    print(f"Total chunks created: {len(chunks)}. Generating Gemini embeddings...")

    sample_res = client.models.embed_content(
        model=EMBED_MODEL,
        contents=chunks[0]["text"],
    )
    vector_size = len(sample_res.embeddings[0].values)

    if qdrant.collection_exists(COLLECTION_NAME):
        qdrant.delete_collection(COLLECTION_NAME)

    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )

    batch_size = 40
    for i in range(0, len(chunks), batch_size):
        if i > 0:
            print("Pausing 35s to respect Gemini free-tier rate limit...")
            time.sleep(35)

        batch = chunks[i : i + batch_size]
        texts = [item["text"] for item in batch]
        embed_res = client.models.embed_content(model=EMBED_MODEL, contents=texts)

        points = [
            PointStruct(
                id=item["id"],
                vector=emb.values,
                payload={
                    "text": item["text"],
                    "source": item["source"],
                    "page": item["page"],
                },
            )
            for item, emb in zip(batch, embed_res.embeddings)
        ]
        qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
        print(f"Indexed {min(i + batch_size, len(chunks))}/{len(chunks)} chunks")

    print("Ingestion complete! All documents are indexed in Qdrant.")


if __name__ == "__main__":
    ingest_documents()
