import asyncio
import concurrent.futures

from temporalio.client import Client
from temporalio.worker import Worker

from src.config import TEMPORAL_ADDRESS, TEMPORAL_TASK_QUEUE
from temporal.activities import (
    chunk_and_summarize_activity,
    generate_activity,
    grade_documents_activity,
    grade_generation_activity,
    parse_pdf_activity,
    retrieve_activity,
    rewrite_query_activity,
    store_document_activity,
)
from temporal.workflows import AnswerQueryWorkflow, IngestDocumentWorkflow


async def main():
    client = await Client.connect(TEMPORAL_ADDRESS)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as activity_executor:
        worker = Worker(
            client,
            task_queue=TEMPORAL_TASK_QUEUE,
            workflows=[IngestDocumentWorkflow, AnswerQueryWorkflow],
            activities=[
                parse_pdf_activity,
                chunk_and_summarize_activity,
                store_document_activity,
                retrieve_activity,
                grade_documents_activity,
                rewrite_query_activity,
                generate_activity,
                grade_generation_activity,
            ],
            activity_executor=activity_executor,
        )
        print(f"SmartDoc worker listening on task queue '{TEMPORAL_TASK_QUEUE}' at {TEMPORAL_ADDRESS}")
        await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
