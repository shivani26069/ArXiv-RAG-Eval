import os
from dotenv import load_dotenv
from groq import Groq
from retrieval import retrieve

load_dotenv()

client_groq = Groq(api_key=os.getenv("GROQ_API_KEY"))


def answer(question: str):
    chunks = retrieve(question)

    context = ""
    for i, chunk in enumerate(chunks):
        # Truncate chunk to first 300 chars to save tokens
        text_preview = chunk['text'][:600]
        context += f"\n[{i+1}] {chunk['source']}:\n{text_preview}...\n"

    prompt = f"""Answer using only this context. If not found, say so.

Context:
{context}
Question: {question}\nAnswer:"""

    response = client_groq.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content, chunks


if __name__ == "__main__":
    question = "What metrics does ARES use to evaluate RAG systems?"
    answer_text, sources = answer(question)

    print("\n=== ANSWER ===")
    print(answer_text)

    print("\n=== SOURCES ===")
    for chunk in sources:
        print(f"- {chunk['source']} (score: {chunk['score']:.4f})")