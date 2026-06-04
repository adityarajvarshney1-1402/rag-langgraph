# Hybrid Retriever implementation
from retrievers.bm25 import BM25Retriever
from retrievers.vector import VectorRetriever

class HybridRetriever:
    def __init__(self):
        self.bm25 = BM25Retriever()
        self.vector = VectorRetriever()
    
    def retrieve(self, query, k_bm25=4, k_vector=4, k_final=5):
        bm25_docs = self.bm25.retrieve(query, k=k_bm25)
        vector_docs = self.vector.retrieve(query, k=k_vector)

        merged = {}

        # Add BM25 docs first (lexical priority)
        for d in bm25_docs:
            merged[d["id"]] = {
                **d,
                "score": 1.0  # implicit priority
            }

        # Merge vector docs
        for d in vector_docs:
            if d["id"] in merged:
                merged[d["id"]]["score"] += 1.0  # boost if both agree
            else:
                merged[d["id"]] = {
                    **d,
                    "score": 0.8
                }

        # Sort by score
        ranked = sorted(
            merged.values(),
            key=lambda x: x["score"],
            reverse=True
        )

        return ranked[:k_final]
