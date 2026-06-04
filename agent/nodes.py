from agent.state import RAGState
from retrievers.hybrid import HybridRetriever
from langchain_ollama import OllamaLLM

# -------------------------------------------------
# Shared resources (initialized once)
# -------------------------------------------------

hybrid = HybridRetriever()
llm = OllamaLLM(model="phi3:mini")

# -------------------------------------------------
# 1. Intent Guard Node
# -------------------------------------------------

def intent_guard_node(state: RAGState) -> RAGState:
    """
    Blocks non-QA tasks such as document generation,
    tutorials, manuals, LaTeX, or multi-step creative requests.
    """
    q = state["question"].lower()

    forbidden_keywords = [
        "write",
        "construct",
        "generate",
        "create",
        "document",
        "manual",
        "latex",
        "section",
        "appendix",
        "visual",
        "flowchart",
        "case study",
        "tutorial"
    ]

    if any(k in q for k in forbidden_keywords):
        return {
            **state,
            "intent": "forbidden",
            "decision": "refuse"
        }

    return {
        **state,
        "intent": "qa",
        "decision": "retrieve"
    }

# -------------------------------------------------
# 2. Retrieval Node (Hybrid BM25 + FAISS)
# -------------------------------------------------

def retrieve_node(state: RAGState) -> RAGState:
    """
    Performs hybrid retrieval only if intent is allowed.
    """
    if state.get("decision") == "refuse":
        return {
            **state,
            "retrieved_docs": []
        }

    docs = hybrid.retrieve(state["question"])

    if not docs:
        return {
            **state,
            "decision": "refuse",
            "retrieved_docs": []
        }

    return {
        **state,
        "retrieved_docs": docs
    }

# -------------------------------------------------
# 3. Answer Node (EXTRACTIVE + EVIDENCE-BOUND)
# -------------------------------------------------

def answer_node(state: RAGState) -> RAGState:
    """
    Produces answers by extracting and minimally rewriting
    evidence from retrieved documentation only.
    """

    # Hard refusal (intent or retrieval failure)
    if state.get("decision") == "refuse":
        return {
            **state,
            "answer": (
                "I can only answer direct questions based on the provided documentation. "
                "I cannot generate documents, manuals, or perform multi-step content creation tasks."
            )
        }

    docs = state["retrieved_docs"]

    # -------------------------------------------------
    # HARD EVIDENCE CHECK
    # -------------------------------------------------
    question_terms = [
        t.lower() for t in state["question"].split()
        if len(t) > 3
    ]

    evidence_found = any(
        term in d["text"].lower()
        for d in docs
        for term in question_terms
    )

    if not evidence_found or len(docs) < 2:
        return {
            **state,
            "answer": "I don’t have enough information in the documentation to answer this."
        }

    # -------------------------------------------------
    # Build grounded context
    # -------------------------------------------------

    context = "\n\n".join(
        f"[{d['id']}] {d['text']}"
        for d in docs
    )

    # -------------------------------------------------
    # EXTRACTIVE PROMPT (NO INFERENCE ALLOWED)
    # -------------------------------------------------

    prompt = f"""
You are a documentation assistant.

STRICT RULES:
- Select ONLY sentences that directly answer the question.
- Rewrite them minimally for clarity.
- Do NOT add new information.
- Do NOT generalize or infer.
- Do NOT combine ideas that are not explicitly stated together.
- If the context does not clearly answer the question, reply exactly:
"I don’t have enough information in the documentation to answer this."

Context:
{context}

Question:
{state['question']}

Answer (bullet points, max 3):
"""

    answer = llm.invoke(prompt)

    sources = "\n".join(
        f"- {d['id']} ({d['section']})"
        for d in docs
    )

    return {
        **state,
        "answer": f"{answer}\n\nSources:\n{sources}"
    }
