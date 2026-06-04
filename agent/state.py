# State definition for LangGraph
from typing import TypedDict, List, Dict


class RAGState(TypedDict):
    question: str
    retrieved_docs: List[Dict]
    answer: str
    decision: str
    intent: str
