markdown
# Custom Retrieval-Augmented Generation (RAG) Pipeline

A lightweight, framework-free Retrieval-Augmented Generation (RAG) command-line tool built from scratch in Python. It embeds a local corpus of Markdown and text documents, retrieves the top-5 most relevant chunks via NumPy cosine similarity, and generates strictly grounded answers with structured source citations using the Google Gemini API.

## Project Structure

```text
.
├── ask.py                          # Main CLI script (indexing, retrieval, generation)
├── docs/
│   ├── __init__.py                 # Package marker for schema import
│   ├── citation_rag_res_schema.py  # Pydantic schemas for structured JSON output
│   └── *.md / *.txt                # Knowledge base documents (10+ files)
├── vector_store.json               # Auto-generated local vector store (gitignored)
├── examples.md                     # Sample test queries, outputs, and refusal tests
├── README.md                       # Project documentation
├── pyproject.toml                  # Project dependencies
└── .env                            # API key configuration (gitignored)
```

## Setup & Installation

1. **Install dependencies** (using `uv` or `pip`):
   ```bash
   uv add google-genai numpy pydantic python-dotenv
   ```

2. **Configure your API key**:
   Create a `.env` file in the root directory and add your Gemini API key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

3. **Add documents**:
   Place at least 10 `.txt` or `.md` files inside the `docs/` directory.

## How to Run

Run `ask.py` from the root directory with your question in quotes:

```bash
uv run ask.py "What are the main findings discussed in the documents?"
```

* **First run:** Automatically reads all `.txt` and `.md` files in `docs/`, chunks them, generates embeddings via `gemini-embedding-001`, and caches the vectors to `vector_store.json`.
* **Subsequent runs:** Loads `vector_store.json` directly for fast retrieval without re-embedding. *(Delete `vector_store.json` if you add or modify files in `docs/`.)*

## Architecture & Design Decisions

* **Zero RAG Frameworks:** Built using only Python standard libraries (`json`, `pathlib`, `sys`), `numpy`, `pydantic`, and the official `google-genai` SDK.
* **Chunking Strategy:** Fixed-size character chunking (`CHUNK_SIZE = 800`) with a 150-character overlap (`CHUNK_OVERLAP = 150`) to preserve context across chunk boundaries without splitting mid-idea.
* **Embedding & Vector Search:** Uses `gemini-embedding-001` (`RETRIEVAL_DOCUMENT` for indexing, `RETRIEVAL_QUERY` for queries) and computes exact cosine similarity with `numpy` to return the top `k = 5` chunks.
* **Grounded Generation & Refusal:** Uses `gemini-2.5-flash` at `temperature = 0.0` with Pydantic structured outputs (`RAGResponse`). If the retrieved chunks do not support an answer, the model refuses with `"I don't know."` and returns an empty citation list.


<img width="1366" height="768" alt="image" src="https://github.com/user-attachments/assets/541cc92c-cbe3-4c9b-85ac-f94b1e707055" />
<img width="1366" height="768" alt="image" src="https://github.com/user-attachments/assets/2c7beabd-d2a0-4666-beb0-d0744c03b5de" />
<img width="1366" height="768" alt="image" src="https://github.com/user-attachments/assets/16e5770a-4df7-41ff-bcad-405a29f3f193" />
<img width="1366" height="768" alt="image" src="https://github.com/user-attachments/assets/c18a1dfd-dc76-4c8c-bfec-d50f9ee59753" />
<img width="1366" height="768" alt="image" src="https://github.com/user-attachments/assets/470720ed-86a7-49df-8a81-4530fc2136fc" />




