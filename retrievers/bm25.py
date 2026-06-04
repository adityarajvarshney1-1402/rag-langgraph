# BM25 Retriever implementation
import json
from rank_bm25 import BM25Okapi

class BM25Retriever:
    def __init__(self, chunks_path="data/chunks.json"):
        with open(chunks_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        self.texts = [c["text"] for c in self.chunks]
        self.tokenized_texts = [t.split() for t in self.texts]

        self.bm25 = BM25Okapi(self.tokenized_texts)

    def retrieve(self, query, k=5):
        tokenized_query = query.split()
        scores = self.bm25.get_scores(tokenized_query)

        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:k]

        return [self.chunks[i] for i in top_indices]
    