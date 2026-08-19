import asyncio
import uuid

from temporalio.client import Client

from src.config import TEMPORAL_ADDRESS, TEMPORAL_TASK_QUEUE
from temporal.workflows import IngestDocumentWorkflow


async def _ingest_document_async(pdf_path: str) -> dict:
    client = await Client.connect(TEMPORAL_ADDRESS)
    return await client.execute_workflow(
        IngestDocumentWorkflow.run,
        pdf_path,
        id=f"ingest-{uuid.uuid4()}",
        task_queue=TEMPORAL_TASK_QUEUE,
    )


def ingest_document(pdf_path: str) -> dict:
    """Sync wrapper for callers (Streamlit, CLI scripts) that aren't already async."""
    return asyncio.run(_ingest_document_async(pdf_path))
