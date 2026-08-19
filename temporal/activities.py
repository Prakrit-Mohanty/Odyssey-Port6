from pathlib import Path

from temporalio import activity
from temporalio.exceptions import ApplicationError

from src import ingest, retriever, self_correction
from src.rag_chain import generate_answer

# These do blocking I/O (OpenAI, ChromaDB) and are intentionally sync `def`s,
# not `async def` — the worker runs them in a thread pool (see temporal/worker.py)
# so they don't stall the event loop the way a blocking call inside `async def`
# would.


@activity.defn
def parse_pdf_activity(pdf_path: str) -> dict:
    filename = Path(pdf_path).name
    pages = ingest.parse_pdf(pdf_path)
    sections = ingest.detect_sections(pages)
    if not sections:
        raise ApplicationError(f"No extractable text found in {filename}", non_retryable=True)
    return {
        "filename": filename,
        "document_id": ingest.slugify(Path(pdf_path).stem),
        "num_pages": len(pages),
        "sections": sections,
    }


@activity.defn
def chunk_and_summarize_activity(sections: list[dict]) -> dict:
    return ingest.chunk_and_summarize(sections)


@activity.defn
def store_document_activity(params: dict) -> dict:
    return ingest.store_document(
        params["document_id"], params["filename"], params["num_pages"], params["chunked"]
    )


@activity.defn
def retrieve_activity(params: dict) -> list[dict]:
    return retriever.hierarchical_retrieve(params["question"], document_id=params.get("document_id"))


@activity.defn
def grade_documents_activity(params: dict) -> list[dict]:
    return self_correction.grade_documents(params["question"], params["chunks"])


@activity.defn
def rewrite_query_activity(question: str) -> str:
    return self_correction.rewrite_query(question)


@activity.defn
def generate_activity(params: dict) -> dict:
    return generate_answer(params["question"], params["chunks"])


@activity.defn
def grade_generation_activity(params: dict) -> bool:
    return self_correction.grade_generation(params["answer"], params["chunks"])
