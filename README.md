# PDF Question Answering (RAG) — Assignment
This project implements a PDF-based Question Answering system using embeddings + retrieval augmented generation (RAG).

## Features
- Upload one or more PDFs
- Extract text & chunk it
- Generate embeddings with SentenceTransformers
- Store & search embeddings using FAISS
- Answer queries using HuggingFace QA model (distilbert)
- Show retrieved chunks & sources

## Setup
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

pip install -r requirements.txt
```

## Run
```bash
streamlit run app.py
```
Then open http://localhost:8501

## Deploy to GitHub
```bash
git init
git branch -M main
git add .
git commit -m "Initial commit - PDF QA assignment"
git remote add origin https://github.com/<username>/pdf-qa-assignment.git
git push -u origin main
```
