import os
import json
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter


RAW_DOCS_PATH = "data/raw_docs"
OUTPUT_PATH = "data/chunks.json"

def extract_text_from_html(file_path):
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)

def load_documents():
    docs = []
    for filename in os.listdir(RAW_DOCS_PATH):
        if filename.endswith(".html"):
            path = os.path.join(RAW_DOCS_PATH, filename)
            text = extract_text_from_html(path)

            docs.append({
                "text": text,
                "source": "scikit-learn",
                "section": filename.replace(".html", ""),
                "url": "https://scikit-learn.org/stable/"
            })
    return docs

def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = []
    chunk_id = 0

    for doc in docs:
        split_texts = splitter.split_text(doc["text"])
        for chunk in split_texts:
            chunks.append({
                "id": f"doc_{chunk_id}",
                "text": chunk,
                "source": doc["source"],
                "section": doc["section"],
                "url": doc["url"]
            })
            chunk_id += 1

    return chunks
def main():
    docs = load_documents()
    chunks = chunk_documents(docs)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)

    print(f"Saved {len(chunks)} chunks to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
