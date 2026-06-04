import json
import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

CHUNKS_PATH = "data/chunks.json"
FAISS_PATH = "retrievers/faiss_index"

with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)

documents = []

for c in chunks:
    documents.append(
        Document(
            page_content=c["text"],
            metadata={
                "id": c["id"],
                "source": c["source"],
                "section": c["section"],
                "url": c["url"]
            }
        )
    )

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.from_documents(documents, embeddings)

os.makedirs(FAISS_PATH, exist_ok=True)
db.save_local(FAISS_PATH)

print(f"FAISS index saved to {FAISS_PATH}")
