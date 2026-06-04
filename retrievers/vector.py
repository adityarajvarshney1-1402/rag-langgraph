# Vector Retriever implementation
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


class VectorRetriever:
    def __init__(self, faiss_path="retrievers/faiss_index"):
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        self.db = FAISS.load_local(
            faiss_path,
            embeddings,
            allow_dangerous_deserialization=True
        )

    def retrieve(self, query, k=5):
        docs = self.db.similarity_search(query, k=k)

        results = []
        for d in docs:
            results.append({
                "id": d.metadata["id"],
                "text": d.page_content,
                "source": d.metadata["source"],
                "section": d.metadata["section"],
                "url": d.metadata["url"]
            })
        return results
