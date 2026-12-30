import io

import pytest
from fastapi.testclient import TestClient

from app.main import app, index
from app.rag import RagIndex, chunk_text, extract_text

client = TestClient(app)

HOTEL = (
    b"The hotel has 40 rooms and 12 beds per floor. "
    b"Check-in starts at 2 PM and check-out is at noon. "
    b"Breakfast is served from 7 AM to 10 AM in the main restaurant."
)
PRICING = (
    b"The nightly rate is 200 SAR in low season. "
    b"During Ramadan the nightly rate rises to 350 SAR."
)


@pytest.fixture(autouse=True)
def clean_index():
    index.documents.clear()
    index.rebuild()
    yield


def make_pdf(text: str) -> bytes:
    # build a tiny PDF by hand so the test needs no extra library
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = io.BytesIO(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode())
    return out.getvalue()


def test_extract_txt_and_pdf():
    assert "40 rooms" in extract_text("a.txt", HOTEL)
    assert "Hello PDF world" in extract_text("a.pdf", make_pdf("Hello PDF world"))
    with pytest.raises(ValueError):
        extract_text("a.docx", b"nope")


def test_chunking_overlaps_and_covers():
    text = " ".join(f"Sentence number {i} about hotels." for i in range(80))
    chunks = chunk_text(text, size=300, overlap=60)
    assert len(chunks) > 3
    assert all(len(c) <= 320 for c in chunks)
    assert "Sentence number 0" in chunks[0]
    assert "Sentence number 79" in chunks[-1]


def test_answer_is_extractive_with_citation():
    idx = RagIndex()
    idx.add_document("hotel.txt", HOTEL)
    idx.add_document("pricing.txt", PRICING)
    result = idx.answer("What time is check-in?")
    assert result["answer"] is not None
    assert "2 PM" in result["answer"]
    assert result["citations"][0]["document"] == "hotel.txt"
    assert result["citations"][0]["score"] > 0


def test_no_relevant_passage_returns_null_answer():
    idx = RagIndex()
    idx.add_document("hotel.txt", HOTEL)
    result = idx.answer("quantum chromodynamics lattice gauge theory")
    assert result["answer"] is None
    assert result["citations"] == []


def test_api_upload_ask_flow():
    r = client.post("/documents", files={"file": ("hotel.txt", HOTEL, "text/plain")})
    assert r.status_code == 201 and r.json()["chunks"] >= 1
    r = client.post("/documents", files={"file": ("pricing.pdf", make_pdf("Rate is 200 SAR"), "application/pdf")})
    assert r.status_code == 201
    assert len(client.get("/documents").json()) == 2
    r = client.post("/ask", json={"question": "When is breakfast served?"})
    assert r.status_code == 200
    body = r.json()
    assert "7 AM" in body["answer"]
    assert body["citations"][0]["document"] == "hotel.txt"


def test_api_errors():
    assert client.post("/ask", json={"question": "hi"}).status_code == 400
    r = client.post("/documents", files={"file": ("x.docx", b"data", "application/octet-stream")})
    assert r.status_code == 422
    assert client.get("/health").json()["status"] == "ok"
