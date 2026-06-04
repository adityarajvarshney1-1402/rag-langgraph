# 📘 Agentic RAG Document Assistant (Local & Free)

A production-style **Retrieval-Augmented Generation (RAG)** system that answers questions from technical documentation using **agentic control**, **hybrid retrieval**, and **hallucination-resistant extractive answering** — built entirely with **free, local tools**.

This project mirrors how real internal documentation assistants are designed in industry.

---

## 🚀 Key Features

- **Agentic RAG with LangGraph** — Explicit state machine: `intent → retrieve → answer`
- **Hybrid Retrieval** — BM25 (exact keyword) + FAISS (semantic) combined ranking
- **Intent Gating & Prompt-Injection Defense** — Blocks off-topic requests
- **Extractive, Evidence-Bound Answering** — No speculation; explicit refusal when evidence is insufficient
- **Fully Local & Free Stack** — Ollama LLM, no paid APIs
- **Evaluation Harness** — Automated tests for grounded answers and refusal correctness
- **Interactive Streamlit Chat UI** — Chat-based interface with cited sources

---

## 🧠 System Architecture

```
User Query
    ↓
Intent Guard (LangGraph)
├── Forbidden → Refusal
└── Allowed
    ↓
Hybrid Retrieval
├── BM25 (lexical search)
├── FAISS (semantic search)
└── Merge + Rank
    ↓
Evidence Check
├── Weak evidence → Refusal
└── Strong evidence
    ↓
Extractive Answering (LLM)
    ↓
Answer + Sources
```

> **Design principle:** The LLM is the final step, not the decision-maker.

---

## 🛠️ Tech Stack

| Layer | Tool |
|-------|------|
| LLM | Ollama (`phi3:mini`) |
| Agent Framework | LangGraph |
| Retrieval | BM25 + FAISS |
| Embeddings | Sentence Transformers |
| UI | Streamlit |
| Language | Python |
| Cost | **100% Free** |

---

## 📁 Project Structure

```
rag-langgraph/
├── agent/          # LangGraph state & nodes
├── retrievers/     # BM25, FAISS, Hybrid retriever
├── data/           # Raw docs & chunked text
├── evaluation/     # Test set & evaluation harness
├── streamlit_app.py
├── app.py          # CLI runner
├── requirements.txt
└── README.md
```

---

## ▶️ How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Pull local LLM
```bash
ollama pull phi3:mini
```

### 3. Run Streamlit UI
```bash
streamlit run streamlit_app.py
```

---

## 🧪 Evaluation

Run the automated evaluation harness:
```bash
python -m evaluation.evaluate
```

**What is evaluated:**
- Correct answering vs refusal
- Prompt-injection resistance
- Groundedness via enforced source citations

---

## 💡 Why This Project Matters

This project demonstrates real-world GenAI system design, including:

- Safe LLM deployment
- Hybrid information retrieval
- Agentic orchestration
- Hallucination prevention
- Automated evaluation

---

## 📌 Future Improvements

- Groundedness scoring (sentence overlap metrics)
- Cross-encoder reranking
- Streaming responses
- Multi-document and multi-source support
- UI debug panel for retrieved chunks