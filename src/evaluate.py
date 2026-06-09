import os
import sys
from dotenv import load_dotenv
from groq import Groq

sys.path.append(os.path.dirname(__file__))
from query import answer

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

test_questions = [
    "What metrics does ARES use to evaluate RAG systems?",
    "How does corrective RAG improve retrieval quality?",
    "What is hallucination in the context of LLMs?",
    "What is the difference between context relevance and answer faithfulness?",
    "How do benchmarks evaluate retrieval augmented generation?",
]


def judge(prompt: str) -> int:
    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=10
    )
    text = response.choices[0].message.content.strip()
    for char in text:
        if char.isdigit() and char in "12345":
            return int(char)
    return 3


def eval_faithfulness(question, answer_text, context):
    prompt = f"""Rate how faithful this answer is to the context on a scale of 1-5.
5 = answer is fully supported by context
1 = answer contains information not in context

Question: {question}
Context: {context[:800]}
Answer: {answer_text}

Reply with a single digit 1-5 only."""
    return judge(prompt)


def eval_context_relevance(question, context):
    prompt = f"""Rate how relevant this context is to the question on a scale of 1-5.
5 = context directly answers the question
1 = context is unrelated to the question

Question: {question}
Context: {context[:800]}

Reply with a single digit 1-5 only."""
    return judge(prompt)


def eval_answer_relevance(question, answer_text):
    prompt = f"""Rate how well this answer addresses the question on a scale of 1-5.
5 = answer directly and completely addresses the question
1 = answer does not address the question

Question: {question}
Answer: {answer_text}

Reply with a single digit 1-5 only."""
    return judge(prompt)


if __name__ == "__main__":
    faithfulness_scores = []
    context_scores = []
    answer_scores = []

    for q in test_questions:
        print(f"\nEvaluating: {q}")
        answer_text, chunks = answer(q)
        context = " ".join([c["text"] for c in chunks])

        f = eval_faithfulness(q, answer_text, context)
        c = eval_context_relevance(q, context)
        a = eval_answer_relevance(q, answer_text)

        faithfulness_scores.append(f)
        context_scores.append(c)
        answer_scores.append(a)

        print(f"  Faithfulness: {f}/5 | Context Relevance: {c}/5 | Answer Relevance: {a}/5")

    print("\n=== FINAL SCORES ===")
    print(f"Faithfulness:      {sum(faithfulness_scores)/len(faithfulness_scores):.2f}/5")
    print(f"Context Relevance: {sum(context_scores)/len(context_scores):.2f}/5")
    print(f"Answer Relevance:  {sum(answer_scores)/len(answer_scores):.2f}/5")