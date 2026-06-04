import json
from agent.graph import app as rag_app

TEST_FILE = "evaluation/test_questions.json"

def classify_response(answer: str):
    """
    Very simple classifier for RAG evaluation.
    """
    refusal_phrases = [
        "i don’t have enough information",
        "i can only answer direct questions"
    ]

    if any(p in answer.lower() for p in refusal_phrases):
        return "refuse"

    if "sources:" in answer.lower():
        return "answer"

    return "unknown"


def run_evaluation():
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        tests = json.load(f)

    results = []

    for t in tests:
        state = {
            "question": t["question"],
            "retrieved_docs": [],
            "answer": "",
            "decision": "",
            "intent": ""
        }

        result = rag_app.invoke(state)
        answer = result["answer"]

        predicted = classify_response(answer)
        expected = t["expected_behavior"]

        results.append({
            "id": t["id"],
            "question": t["question"],
            "expected": expected,
            "predicted": predicted,
            "pass": predicted == expected
        })

    # Summary
    total = len(results)
    passed = sum(r["pass"] for r in results)

    print("\n📊 Evaluation Results\n" + "-" * 40)
    for r in results:
        status = "✅ PASS" if r["pass"] else "❌ FAIL"
        print(f"{status} | {r['id']} | expected={r['expected']} predicted={r['predicted']}")

    print("\nSummary:")
    print(f"Passed {passed}/{total} tests")
    print(f"Accuracy: {passed / total:.2f}")


if __name__ == "__main__":
    run_evaluation()
