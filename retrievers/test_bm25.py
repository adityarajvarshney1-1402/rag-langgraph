from bm25 import BM25Retriever

bm25 = BM25Retriever()

results = bm25.retrieve("What does StandardScaler do?", k=3)

for r in results:
    print("-" * 50)
    print(r["text"][:300])
