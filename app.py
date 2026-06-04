# Main application entry point
from agent.graph import app

while True:
    question = input("\nAsk a question (or 'exit'): ")

    if question.lower() == "exit":
        break

    state = {
        "question": question,
        "retrieved_docs": [],
        "answer": "",
        "decision": ""
    }

    result = app.invoke(state)

    print("\nAnswer:")
    print(result["answer"])
