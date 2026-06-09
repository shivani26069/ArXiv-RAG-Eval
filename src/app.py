import os
import sys
import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(__file__))
from query import answer
from evaluate import eval_faithfulness, eval_context_relevance, eval_answer_relevance

load_dotenv()

st.set_page_config(page_title="ArXiv RAG", page_icon="📄", layout="wide")

st.title("📄 ArXiv RAG — Research Paper Q&A")
st.markdown("Ask questions about RAG evaluation, hallucination detection, and retrieval benchmarks.")

question = st.text_input("Ask a question:", placeholder="e.g. What metrics does ARES use to evaluate RAG systems?")

show_eval = st.toggle("Show evaluation scores", value=True)

if st.button("Ask") and question.strip():
    with st.spinner("Retrieving and generating answer..."):
        answer_text, chunks = answer(question)

    st.markdown("### Answer")
    st.write(answer_text)

    if show_eval:
        with st.spinner("Evaluating answer quality..."):
            context = " ".join([c["text"] for c in chunks])
            f = eval_faithfulness(question, answer_text, context)
            c = eval_context_relevance(question, context)
            a = eval_answer_relevance(question, answer_text)

        st.markdown("### Evaluation Scores")
        col1, col2, col3 = st.columns(3)
        col1.metric("Faithfulness", f"{f}/5")
        col2.metric("Context Relevance", f"{c}/5")
        col3.metric("Answer Relevance", f"{a}/5")

    st.markdown("### Sources")
    for i, chunk in enumerate(chunks):
        with st.expander(f"[{i+1}] {chunk['source']} — score: {chunk['score']:.4f}"):
            st.write(chunk["text"][:600])
