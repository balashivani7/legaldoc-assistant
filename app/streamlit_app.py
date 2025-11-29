import sys
import os

# Fix import path so Streamlit can find src/
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

import streamlit as st
from pathlib import Path
import tempfile
from src.ingest import extract_and_save

# FAST Summarizer + Embeddings
from transformers import pipeline
from sentence_transformers import SentenceTransformer
import numpy as np

# Load t5-small for FAST summarization (loads instantly)
@st.cache_resource
def load_summarizer():
    return pipeline("summarization", model="t5-small", tokenizer="t5-small")

# Load Sentence-BERT for fast Q&A embedding search
@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

summarizer = load_summarizer()
embedder = load_embedder()

# Streamlit App
st.set_page_config(page_title="LegalDoc Assistant", page_icon="📄", layout="centered")

st.title("📄 LegalDoc Assistant")
st.write("Upload a legal PDF → Extract text → Summarize → Ask questions")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    temp.write(uploaded_file.getbuffer())
    temp.flush()

    st.success("PDF uploaded successfully!")

    extracted_text = extract_and_save(temp.name)

    if not extracted_text.strip():
        st.error("Could not extract text — PDF might be scanned.")
    else:
        st.subheader("Extracted Text Preview")
        st.code("\n".join(extracted_text.splitlines()[:30]))

        # --------------------
        # Summarization Section
        # --------------------
        st.subheader("📝 Summarize Document")

        if st.button("Summarize"):
            with st.spinner("Summarizing..."):
                summary = summarizer(
                    extracted_text[:800],  # t5-small works best with smaller chunks
                    max_length=120,
                    min_length=30,
                    do_sample=False
                )[0]["summary_text"]
            st.success("Summary:")
            st.write(summary)

        # --------------------
        # Question Answering Section
        # --------------------
        st.subheader("❓ Ask a Question About the Document")

        question = st.text_input("Enter your question")

        if st.button("Get Answer"):
            if question.strip():
                with st.spinner("Searching for answer..."):
                    sentences = extracted_text.split(". ")
                    embeddings = embedder.encode(sentences)
                    q_emb = embedder.encode([question])[0]
                    scores = np.dot(embeddings, q_emb)
                    answer = sentences[int(np.argmax(scores))]
                st.success("Answer:")
                st.write(answer)
            else:
                st.error("Please enter a question.")
