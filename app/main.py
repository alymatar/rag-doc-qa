from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

load_dotenv()

from app.rag import RagIndex

app = FastAPI(title="RAG Document Q&A")
index = RagIndex()


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok", "documents": len(index.documents)}


@app.post("/documents", status_code=201)
async def upload(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    try:
        doc = index.add_document(file.filename or "upload.txt", data)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"doc_id": doc.doc_id, "filename": doc.filename, "chunks": len(doc.chunks)}


@app.get("/documents")
def list_documents():
    return [
        {"doc_id": d.doc_id, "filename": d.filename, "chunks": len(d.chunks)}
        for d in index.documents.values()
    ]


@app.post("/ask")
def ask(req: AskRequest):
    if not index.documents:
        raise HTTPException(400, "No documents uploaded yet")
    return index.answer(req.question, top_k=req.top_k)
