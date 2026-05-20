import os
import numpy as np
from groq import Groq
from PyPDF2 import PdfReader
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

chunk_store = []

# ── 1. Extract Text ─────────────────────────────────────
def extract_text(file_path: str) -> str:
    if file_path.endswith(".pdf"):
        reader = PdfReader(file_path)
        return "\n".join(page.extract_text() for page in reader.pages if page.extract_text())
    else:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

# ── 2. Chunk Text ───────────────────────────────────────
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list:
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i: i + chunk_size])
        chunks.append(chunk)
    return chunks

# ── 3. Simple Keyword Search (No PyTorch!) ──────────────
def retrieve(query: str, chunks: list, top_k: int = 3) -> list:
    query_words = set(query.lower().split())
    scores = []
    for chunk in chunks:
        chunk_words = set(chunk.lower().split())
        score = len(query_words & chunk_words)
        scores.append(score)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in top_indices]

# ── 4. Generate Answer ──────────────────────────────────
def generate_answer(query: str, context_chunks: list) -> str:
    context = "\n\n---\n\n".join(context_chunks)
    prompt = f"""You are a helpful assistant. Answer using ONLY the context below.
If the answer is not found, say "I couldn't find that in the uploaded document."

Context:
{context}

Question: {query}
Answer:"""
    response = client.chat.completions.create(
        model="llama3-8b-8192",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return response.choices[0].message.content

# ── 5. Main Pipeline ────────────────────────────────────
def process_and_answer(file_path: str, query: str) -> str:
    text = extract_text(file_path)
    chunks = chunk_text(text)
    relevant = retrieve(query, chunks)
    return generate_answer(query, relevant)
    
    
