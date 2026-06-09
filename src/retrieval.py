import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = "arxiv_rag"
TOP_K = 3

client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=60)
# Must match the embedding model used in ingest.py!
embedder = SentenceTransformer("all-MiniLM-L6-v2")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # 384 dimensions


def retrieve(query: str, top_k: int = TOP_K):
    query_vector = embedder.encode(query).tolist()

    results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        limit=top_k,
        with_payload=True,
    )

    chunks = []
    for r in results:
        chunks.append({
            "text": r.payload["text"],
            "source": r.payload["source"],
            "chunk_index": r.payload["chunk_index"],
            "score": r.score,
        })

    return chunks


if __name__ == "__main__":
    query = "What metrics does ARES use to evaluate RAG systems?"
    results = retrieve(query)

    for i, chunk in enumerate(results):
        print(f"\n--- Result {i+1} | Score: {chunk['score']:.4f} | Source: {chunk['source']}")
        print(chunk["text"][:300])