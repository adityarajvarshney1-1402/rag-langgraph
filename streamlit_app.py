import streamlit as st
from agent.graph import app as rag_app

# -------------------------------------------------
# Page config
# -------------------------------------------------

st.set_page_config(
    page_title="📘 Technical Docs RAG Assistant",
    page_icon="📘",
    layout="centered"
)

st.title("📘 Technical Documentation Assistant")
st.caption("Agentic RAG with Hybrid Search (BM25 + FAISS)")

# -------------------------------------------------
# Session state (chat memory)
# -------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# -------------------------------------------------
# Render chat history
# -------------------------------------------------

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# -------------------------------------------------
# Chat input
# -------------------------------------------------

question = st.chat_input("Ask a question about the documentation...")

if question:
    # Show user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Initial agent state
    state = {
        "question": question,
        "retrieved_docs": [],
        "answer": "",
        "decision": "",
        "intent": ""
    }

    # Run LangGraph agent
    result = rag_app.invoke(state)
    answer = result["answer"]

    # Show assistant response
    with st.chat_message("assistant"):
        st.markdown(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
