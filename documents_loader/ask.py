import json
import os
import sys
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

DOCS_DIR = Path("docs")
INDEX_FILE = Path("vector_store.json")
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 5

EMBED_MODEL = "gemini-embedding-001"
LLM_MODEL = "gemini-3.8-flash"

client = genai.Client()


# --- 1. Structured Output Schema ---
class Citation(BaseModel):
    source_file: str = Field(description="Exact filename of the cited document")
    chunk_id: str = Field(description="Exact ID of the cited chunk (e.g., 'rules.txt_chunk_0')")


class RAGResponse(BaseModel):
    answer: str = Field(
        description="Answer grounded ONLY in the retrieved chunks, or 'I don't know.' if unsupported."
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="List of source files and chunk IDs supporting the answer. Empty if refusing.",
    )


# --- 2. Load & Chunk Documents ---
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start += chunk_size - overlap
    return chunks


def build_index() -> list[dict]:
    records = []
    if not DOCS_DIR.exists():
        raise FileNotFoundError(f"Create a '{DOCS_DIR}' folder and add 10+ .txt/.md files first.")

    files = sorted(
        [f for f in DOCS_DIR.iterdir() if f.is_file() and f.suffix.lower() in {".txt", ".md"}]
    )
    if not files:
        raise ValueError(f"No .txt or .md files found in '{DOCS_DIR}'.")

    print(f"Embedding chunks from {len(files)} documents...")
    for file_path in files:
        content = file_path.read_text(encoding="utf-8").strip()
        text_chunks = chunk_text(content)
        for idx, chunk in enumerate(text_chunks):
            chunk_id = f"{file_path.name}_chunk_{idx}"
            res = client.models.embed_content(
                model=EMBED_MODEL,
                contents=chunk,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
            )
            records.append(
                {
                    "chunk_id": chunk_id,
                    "source_file": file_path.name,
                    "text": chunk,
                    "embedding": res.embeddings[0].values,
                }
            )

    INDEX_FILE.write_text(json.dumps(records), encoding="utf-8")
    print(f"Saved {len(records)} chunks to {INDEX_FILE}.")
    return records


def load_or_create_index() -> list[dict]:
    if INDEX_FILE.exists():
        return json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    return build_index()


# --- 3. Cosine Similarity Search ---
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom != 0 else 0.0


def retrieve_top_k(query: str, index: list[dict], k: int = TOP_K) -> list[dict]:
    res = client.models.embed_content(
        model=EMBED_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    query_vec = np.array(res.embeddings[0].values, dtype=np.float32)

    scored = []
    for item in index:
        doc_vec = np.array(item["embedding"], dtype=np.float32)
        score = cosine_similarity(query_vec, doc_vec)
        scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:k]]


# --- 4. Generate Grounded Answer with Citations ---
def answer_question(question: str, top_chunks: list[dict]) -> RAGResponse:
    context_blocks = []
    for c in top_chunks:
        context_blocks.append(
            f"[source_file: {c['source_file']} | chunk_id: {c['chunk_id']}]\n{c['text']}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)

    system_instruction = (
        "You are a strict document QA assistant. Answer the user's question using ONLY the "
        "provided context chunks. Do NOT use outside knowledge or guess. "
        "If the context does not contain enough information to answer the question, respond with "
        "'I don't know.' and return an empty citations list. "
        "Every claim in your answer must be backed by the exact source_file and chunk_id."
    )

    prompt = f"Context Chunks:\n{context_text}\n\nQuestion: {question}"

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=RAGResponse,
            temperature=0.0,
        ),
    )
    return RAGResponse.model_validate_json(response.text)


def main():
    if len(sys.argv) < 2:
        print('Usage: uv run ask.py "your question"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    index = load_or_create_index()
    top_chunks = retrieve_top_k(question, index, k=TOP_K)
    result = answer_question(question, top_chunks)

    print("\n=== ANSWER ===")
    print(result.answer)

    print("\n=== CITATIONS ===")
    if not result.citations:
        print("None (Refusal)")
    else:
        for cit in result.citations:
            print(f"- {cit.source_file} ({cit.chunk_id})")


if __name__ == "__main__":
    main()
