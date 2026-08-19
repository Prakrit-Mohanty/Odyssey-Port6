import re
from pathlib import Path

import chromadb
import pymupdf
from chromadb.utils import embedding_functions
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI

from src.config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    GENERATION_MODEL,
    OPENAI_API_KEY,
)

# "Strong" signals are explicit structure (numbering, ALL CAPS) — trustworthy
# enough to always start a new section. "Weak" is the Title-Case fallback,
# which also fires on ordinary label/value table rows ("Employee ID", "Band",
# "Reporting Manager" ...) — see detect_sections for how that's guarded.
_STRONG_HEADING_PATTERNS = [
    re.compile(r"^(chapter|section)\s+\d+", re.I),
    # Requires an actual period in the numbering ("5.1 X", "5.1.2 X", "5. X") —
    # NOT optional, or this also matches plain dates like "3 February 2023"
    # (digit, space, capitalized word), which have no period at all.
    re.compile(r"^\d+(?:\.\d+)+\.?\s+[A-Z]"),
    re.compile(r"^\d+\.\s+[A-Z]"),
    re.compile(r"^[A-Z][A-Z\s\-/&]{3,60}$"),
]

# A weak heading only gets to split off a new section once the current one has
# accumulated at least this many characters of body text. Below that, it's
# almost certainly a table row label rather than a real heading, and treating
# it as one silently shreds the row into disconnected, wrongly-titled fragments
# — e.g. cutting a personnel record off right after a field label with the
# value itself landing in the next, wrongly-titled fragment. Tied to CHUNK_SIZE
# rather than an independent magic number: once a section has grown to roughly
# one chunk's worth of content, the chunk splitter (with overlap) can take over
# dividing it further without losing section-level coherence.
_MIN_CHARS_FOR_WEAK_SPLIT = CHUNK_SIZE


def _is_strong_heading(line: str) -> bool:
    if not line or len(line) > 90 or line.endswith((".", ",", ";")):
        return False
    return any(pattern.match(line) for pattern in _STRONG_HEADING_PATTERNS)


def _is_weak_heading(line: str) -> bool:
    if not line or len(line) > 90 or line.endswith((".", ",", ";")):
        return False
    words = line.split()
    if 1 < len(words) <= 10:
        capitalized = sum(1 for w in words if w[:1].isupper())
        return capitalized / len(words) >= 0.7
    return False


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", name.strip().lower()).strip("-")
    return slug or "document"


def parse_pdf(pdf_path: str) -> list[tuple[int, str]]:
    doc = pymupdf.open(pdf_path)
    pages = [(i + 1, page.get_text("text")) for i, page in enumerate(doc)]
    doc.close()
    return pages


def detect_sections(pages: list[tuple[int, str]]) -> list[dict]:
    if not pages:
        return []

    sections = []
    current_title = "Introduction"
    current_start = pages[0][0]
    current_lines: list[tuple[int, str]] = []

    def flush(end_page: int):
        if not current_lines:
            return
        pages_covered = sorted({p for p, _ in current_lines})
        sections.append(
            {
                "title": current_title,
                "start_page": pages_covered[0],
                "end_page": pages_covered[-1],
                "text": "\n".join(line for _, line in current_lines),
            }
        )

    for page_num, text in pages:
        for raw_line in text.split("\n"):
            line = raw_line.strip()
            accumulated_chars = sum(len(l) for _, l in current_lines)
            is_heading = _is_strong_heading(line) or (
                _is_weak_heading(line) and accumulated_chars >= _MIN_CHARS_FOR_WEAK_SPLIT
            )
            if is_heading:
                flush(page_num)
                current_title = line
                current_start = page_num
                current_lines = []
            elif line:
                current_lines.append((page_num, line))

    flush(pages[-1][0])
    return [s for s in sections if s["text"].strip()]


def _chat(client: OpenAI, system: str, user: str) -> str:
    response = client.chat.completions.create(
        model=GENERATION_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0,
    )
    return response.choices[0].message.content.strip()


def summarize_section(client: OpenAI, section_text: str) -> str:
    return _chat(
        client,
        "Summarize the following document section in 2-3 sentences, optimized for "
        "semantic search retrieval. Be specific about what topics it covers.",
        section_text[:6000],
    )


def summarize_document(client: OpenAI, section_summaries: list[str]) -> str:
    return _chat(
        client,
        "Summarize this document in 2-4 sentences based on its section summaries, "
        "optimized for semantic search retrieval.",
        "\n".join(section_summaries)[:6000],
    )


def get_chroma_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=CHROMA_DIR)


def get_collections(client: chromadb.ClientAPI):
    ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=OPENAI_API_KEY, model_name=EMBEDDING_MODEL
    )
    documents = client.get_or_create_collection("documents", embedding_function=ef)
    sections = client.get_or_create_collection("sections", embedding_function=ef)
    chunks = client.get_or_create_collection("chunks", embedding_function=ef)
    return documents, sections, chunks


def chunk_and_summarize(sections: list[dict]) -> dict:
    """Chunk + summarize each section, then summarize the document from those
    section summaries. Kept separate from storage so Temporal can retry this
    (LLM-call-heavy) step independently of parsing or embedding."""
    client = OpenAI(api_key=OPENAI_API_KEY)
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    enriched_sections = []
    section_summaries = []
    for section in sections:
        # The section title often carries the only identifying info (a name, a
        # policy area) — the body text alone frequently doesn't repeat it (e.g.
        # a personnel record's rows never spell out whose row it is). Without
        # the title in the embedded text, retrieval for "what's X's band?"
        # has no "X" token to match against at all.
        titled_text = f"{section['title']}\n{section['text']}"
        summary = summarize_section(client, titled_text)
        section_summaries.append(summary)
        enriched_sections.append(
            {**section, "summary": summary, "chunks": splitter.split_text(titled_text)}
        )

    doc_summary = summarize_document(client, section_summaries)
    return {"doc_summary": doc_summary, "sections": enriched_sections}


def store_document(document_id: str, filename: str, num_pages: int, chunked: dict) -> dict:
    """Embed and persist a chunked/summarized document across the 3 Chroma collections."""
    chroma_client = get_chroma_client()
    col_documents, col_sections, col_chunks = get_collections(chroma_client)

    # Re-ingesting the same file replaces its prior entries rather than duplicating them.
    col_documents.delete(where={"document_id": document_id})
    col_sections.delete(where={"document_id": document_id})
    col_chunks.delete(where={"document_id": document_id})

    sections = chunked["sections"]
    section_ids, section_docs, section_metas = [], [], []
    chunk_ids, chunk_docs, chunk_metas = [], [], []

    for idx, section in enumerate(sections):
        section_id = f"{document_id}__sec{idx}"
        section_ids.append(section_id)
        section_docs.append(section["summary"])
        section_metas.append(
            {
                "document_id": document_id,
                "filename": filename,
                "title": section["title"],
                "start_page": section["start_page"],
                "end_page": section["end_page"],
            }
        )

        for cidx, chunk_text in enumerate(section["chunks"]):
            chunk_ids.append(f"{section_id}__chunk{cidx}")
            chunk_docs.append(chunk_text)
            chunk_metas.append(
                {
                    "document_id": document_id,
                    "section_id": section_id,
                    "filename": filename,
                    "section_title": section["title"],
                    "start_page": section["start_page"],
                    "end_page": section["end_page"],
                    "chunk_index": cidx,
                }
            )

    col_documents.add(
        ids=[document_id],
        documents=[chunked["doc_summary"]],
        metadatas=[
            {
                "document_id": document_id,
                "filename": filename,
                "num_sections": len(sections),
                "num_pages": num_pages,
            }
        ],
    )
    if section_ids:
        col_sections.add(ids=section_ids, documents=section_docs, metadatas=section_metas)
    if chunk_ids:
        col_chunks.add(ids=chunk_ids, documents=chunk_docs, metadatas=chunk_metas)

    return {
        "document_id": document_id,
        "filename": filename,
        "num_pages": num_pages,
        "num_sections": len(sections),
        "num_chunks": len(chunk_ids),
    }


def ingest_document(pdf_path: str) -> dict:
    pdf_path = str(pdf_path)
    filename = Path(pdf_path).name
    document_id = slugify(Path(pdf_path).stem)

    pages = parse_pdf(pdf_path)
    sections = detect_sections(pages)
    if not sections:
        raise ValueError(f"No extractable text found in {filename}")

    chunked = chunk_and_summarize(sections)
    return store_document(document_id, filename, len(pages), chunked)


def ingest_directory(directory: str) -> list[dict]:
    results = []
    for pdf_path in sorted(Path(directory).glob("*.pdf")):
        results.append(ingest_document(str(pdf_path)))
    return results


def list_ingested_documents() -> list[dict]:
    client = get_chroma_client()
    col_documents, _, _ = get_collections(client)
    result = col_documents.get()
    return result["metadatas"] or []
