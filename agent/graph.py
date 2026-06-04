from langgraph.graph import StateGraph, END
from agent.state import RAGState
from agent.nodes import intent_guard_node, retrieve_node, answer_node

graph = StateGraph(RAGState)

graph.add_node("intent_guard", intent_guard_node)
graph.add_node("retrieve", retrieve_node)
graph.add_node("answer", answer_node)

graph.set_entry_point("intent_guard")

graph.add_edge("intent_guard", "retrieve")
graph.add_edge("retrieve", "answer")
graph.add_edge("answer", END)

app = graph.compile()
