from src.config import K_CHUNKS, K_DOCUMENTS, K_SECTIONS
from src.ingest import get_chroma_client, get_collections


def hierarchical_retrieve(
    question: str,
    k_documents: int = K_DOCUMENTS,
    k_sections: int = K_SECTIONS,
    k_chunks: int = K_CHUNKS,
    document_id: str | None = None,
) -> list[dict]:
    """Cascade: documents -> sections (scoped to those docs) -> chunks (scoped to those sections).

    If document_id is given, skip the document-level search entirely and scope
    straight to that document — an explicit user choice beats a similarity guess.
    """
    client = get_chroma_client()
    col_documents, col_sections, col_chunks = get_collections(client)

    if document_id:
        document_ids = [document_id]
    else:
        doc_result = col_documents.query(query_texts=[question], n_results=k_documents)
        document_ids = doc_result["ids"][0]
        if not document_ids:
            return []

    section_result = col_sections.query(
        query_texts=[question],
        n_results=k_sections,
        where={"document_id": {"$in": document_ids}},
    )
    section_ids = section_result["ids"][0]
    if not section_ids:
        return []

    chunk_result = col_chunks.query(
        query_texts=[question],
        n_results=k_chunks,
        where={"section_id": {"$in": section_ids}},
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for text, metadata, distance in zip(
        chunk_result["documents"][0],
        chunk_result["metadatas"][0],
        chunk_result["distances"][0],
    ):
        chunks.append({"text": text, "metadata": metadata, "distance": distance})
    return chunks
