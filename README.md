# RAG Document Q&A

Upload documents, ask questions, and get answers with citations to the
passages they came from.

## How it works

1. Text is extracted from .txt, .md and .pdf uploads.
2. The text is split into overlapping chunks of about 800 characters.
3. The chunks are indexed with TF-IDF (scikit-learn). No external API
   and no model download, so it runs offline and works with Arabic
   and English text.
4. A question is matched against the chunks with cosine similarity.
5. The answer is the best matching sentence from each retrieved chunk,
   returned with its citation (document, chunk number, score, excerpt).
   There is no LLM, so the answer is copied from your documents and
   cannot be made up. If nothing relevant is found, the API says so.

## Run

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --reload
```

On Windows use `.venv\Scripts\pip` and `.venv\Scripts\uvicorn` instead.

Then open http://127.0.0.1:8000/docs

Settings such as chunk size can be changed in a `.env` file.
Copy `.env.example` to `.env` and edit the values.

## API

```bash
# upload a document
curl -F "file=@hotel.txt" http://127.0.0.1:8000/documents

# ask a question
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What time is check-in?", "top_k": 3}'
```

Example response:

```json
{
  "question": "What time is check-in?",
  "answer": "Check-in starts at 2 PM and check-out is at noon.",
  "citations": [
    {"document": "hotel.txt", "doc_id": "a1b2c3d4e5f6", "chunk": 0,
     "score": 0.42, "excerpt": "The hotel has 40 rooms..."}
  ]
}
```

| Endpoint | Description |
|---|---|
| GET /health | Status and document count |
| POST /documents | Upload a .txt, .md or .pdf file |
| GET /documents | List uploaded documents |
| POST /ask | Ask a question, get an answer with citations |

## Tests

```bash
.venv/bin/pytest -q
```

## Next steps

- Replace TF-IDF with real sentence embeddings.
- Save the index (FAISS or pgvector) instead of keeping it in memory.
- Add an optional LLM step that rewrites the retrieved passages
  while keeping the citations.
