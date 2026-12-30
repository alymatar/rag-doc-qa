import io
import os
import re
import uuid
from dataclasses import dataclass, field

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.05"))


@dataclass
class Chunk:
    doc_id: str
    filename: str
    index: int
    text: str


@dataclass
class Document:
    doc_id: str
    filename: str
    chunks: list[Chunk] = field(default_factory=list)


def extract_text(filename, data):
    name = filename.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "") for page in reader.pages]
        return "\n".join(pages).strip()
    if name.endswith((".txt", ".md")):
        return data.decode("utf-8", errors="replace").strip()
    raise ValueError(f"Unsupported file type: {filename} (use .txt, .md or .pdf)")


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # try to cut at a sentence end instead of mid sentence
            cut = max(text.rfind(". ", start, end), text.rfind("؟ ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


class RagIndex:
    def __init__(self):
        self.documents = {}
        self.chunks = []
        self.vectorizer = None
        self.matrix = None

    def add_document(self, filename, data):
        text = extract_text(filename, data)
        if not text:
            raise ValueError(f"No extractable text in {filename}")
        doc = Document(doc_id=uuid.uuid4().hex[:12], filename=filename)
        doc.chunks = [
            Chunk(doc_id=doc.doc_id, filename=filename, index=i, text=t)
            for i, t in enumerate(chunk_text(text))
        ]
        self.documents[doc.doc_id] = doc
        self.rebuild()
        return doc

    def rebuild(self):
        self.chunks = [c for d in self.documents.values() for c in d.chunks]
        if not self.chunks:
            self.vectorizer = None
            self.matrix = None
            return
        self.vectorizer = TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform([c.text for c in self.chunks])

    def search(self, question, top_k=3):
        if self.vectorizer is None or not question.strip():
            return []
        q = self.vectorizer.transform([question])
        scores = cosine_similarity(q, self.matrix)[0]
        ranked = sorted(zip(self.chunks, scores), key=lambda p: p[1], reverse=True)
        return [(c, float(s)) for c, s in ranked[:top_k] if s >= MIN_SCORE]

    def answer(self, question, top_k=3):
        hits = self.search(question, top_k=top_k)
        if not hits:
            return {
                "question": question,
                "answer": None,
                "message": "No relevant passage found in the uploaded documents.",
                "citations": [],
            }

        sentences = []
        citations = []
        for chunk, score in hits:
            best = best_sentence(chunk.text, question)
            if best and best not in sentences:
                sentences.append(best)
            citations.append({
                "document": chunk.filename,
                "doc_id": chunk.doc_id,
                "chunk": chunk.index,
                "score": round(score, 4),
                "excerpt": chunk.text[:300],
            })
        return {
            "question": question,
            "answer": " ".join(sentences),
            "citations": citations,
        }


def best_sentence(text, question):
    parts = [s.strip() for s in re.split(r"(?<=[.!؟])\s+", text) if s.strip()]
    if not parts:
        return text.strip()
    q_words = set(re.findall(r"\w+", question.lower()))
    return max(parts, key=lambda s: len(q_words & set(re.findall(r"\w+", s.lower()))))
