import asyncio
import uuid

from temporalio.client import Client

from src.config import TEMPORAL_ADDRESS, TEMPORAL_TASK_QUEUE
from temporal.workflows import AnswerQueryWorkflow


async def _answer_question_async(question: str, document_id: str | None) -> dict:
    client = await Client.connect(TEMPORAL_ADDRESS)
    return await client.execute_workflow(
        AnswerQueryWorkflow.run,
        args=[question, document_id],
        id=f"query-{uuid.uuid4()}",
        task_queue=TEMPORAL_TASK_QUEUE,
    )


def answer_question(question: str, document_id: str | None = None) -> dict:
    """Sync wrapper for callers (Streamlit, FastAPI) that aren't already async."""
    return asyncio.run(_answer_question_async(question, document_id))
