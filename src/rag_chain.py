from openai import OpenAI

from src.config import GENERATION_MODEL, OPENAI_API_KEY

SYSTEM_PROMPT = (
    "You are SmartDoc, a document Q&A assistant. Answer ONLY using the provided "
    "context. Do not use outside knowledge and do not guess. If the context does "
    "not contain the answer, respond exactly with: "
    "\"I don't know based on the provided documents.\""
)

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client


def build_context(chunks: list[dict]) -> str:
    blocks = []
    for i, chunk in enumerate(chunks):
        meta = chunk["metadata"]
        blocks.append(
            f"[Source {i + 1}: {meta['filename']}, Section: {meta['section_title']}, "
            f"Page {meta['start_page']}]\n{chunk['text']}"
        )
    return "\n\n".join(blocks)


def format_citations(chunks: list[dict]) -> list[str]:
    seen = set()
    citations = []
    for chunk in chunks:
        meta = chunk["metadata"]
        key = (meta["filename"], meta["section_title"])
        if key in seen:
            continue
        seen.add(key)
        start, end = meta["start_page"], meta["end_page"]
        page_str = f"p. {start}" if start == end else f"pp. {start}-{end}"
        citations.append(f"{meta['filename']} — {meta['section_title']} ({page_str})")
    return citations


def generate_answer(question: str, chunks: list[dict]) -> dict:
    """Generate from already-filtered, relevant chunks. Relevance filtering is
    grade_documents' job (src/self_correction.py) — this assumes it already ran."""
    context = build_context(chunks)
    response = _get_client().chat.completions.create(
        model=GENERATION_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        temperature=0,
    )
    answer = response.choices[0].message.content.strip()
    return {"answer": answer, "citations": format_citations(chunks)}
