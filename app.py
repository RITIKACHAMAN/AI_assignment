import io
import streamlit as st
import fitz
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# Initialize session state variables if not already present
if "model" not in st.session_state:
    st.session_state.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

if "qa" not in st.session_state:
    st.session_state.qa = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")

if "index" not in st.session_state:
    st.session_state.index = None

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "sources" not in st.session_state:
    st.session_state.sources = []


# ---------- Utility Functions ----------

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract all text from a PDF file given its raw bytes"""
    text_parts = []
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page in doc:
            text_parts.append(page.get_text("text"))
    return "\n".join(text_parts)


def chunk_text(text, chunk_size=700, overlap=150):
    """Split text into overlapping chunks for embedding"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
        if start >= len(text):
            break
    return chunks


def embed_chunks(model, chunks):
    """Convert text chunks into vector embeddings"""
    return model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True).astype("float32")


# ---------- Streamlit UI ----------

st.title("📄 PDF Question Answering (RAG)")

uploaded = st.file_uploader("Upload one or more PDFs", type="pdf", accept_multiple_files=True)

# Indexing PDFs
if uploaded and st.button("Index PDFs"):
    texts, sources = [], []
    for f in uploaded:
        raw = f.read()
        text = extract_text_from_pdf(raw)
        chunks = chunk_text(text)
        texts.extend(chunks)
        sources.extend([f.name] * len(chunks))

    embeddings = embed_chunks(st.session_state.model, texts)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    faiss.normalize_L2(embeddings)
    index.add(embeddings)

    st.session_state.index = index
    st.session_state.chunks = texts
    st.session_state.sources = sources

    st.success(f"✅ Indexed {len(texts)} text chunks from {len(uploaded)} file(s).")


# Question Answering
question = st.text_input("Ask a question about the PDFs")
top_k = st.slider("Number of chunks to retrieve (Top K)", 1, 5, 3)

if st.button("Get Answer") and question and st.session_state.index:
    q_emb = st.session_state.model.encode([question], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    faiss.normalize_L2(q_emb)
    D, I = st.session_state.index.search(q_emb, top_k)

    context = " ".join([st.session_state.chunks[i] for i in I[0] if i >= 0])
    result = st.session_state.qa({"question": question, "context": context})

    st.subheader("Answer")
    st.write(result["answer"])
    st.caption(f"Confidence Score: {result['score']:.3f}")

    st.markdown("**Retrieved context:**")
    st.write(context)
