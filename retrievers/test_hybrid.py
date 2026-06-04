from retrievers.hybrid import HybridRetriever

hybrid = HybridRetriever()

results = hybrid.retrieve("What does StandardScaler do?")

for r in results:
    print("=" * 60)
    print(f"Score: {r['score']}")
    print(r["text"][:300])
