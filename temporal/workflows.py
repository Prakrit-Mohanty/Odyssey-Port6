from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    from src.config import MAX_SELF_CORRECTION_ATTEMPTS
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

_DEFAULT_RETRY = RetryPolicy(maximum_attempts=3)


@workflow.defn
class IngestDocumentWorkflow:
    @workflow.run
    async def run(self, pdf_path: str) -> dict:
        parsed = await workflow.execute_activity(
            parse_pdf_activity,
            pdf_path,
            start_to_close_timeout=timedelta(minutes=2),
            retry_policy=_DEFAULT_RETRY,
        )

        chunked = await workflow.execute_activity(
            chunk_and_summarize_activity,
            parsed["sections"],
            start_to_close_timeout=timedelta(minutes=5),
            retry_policy=_DEFAULT_RETRY,
        )

        return await workflow.execute_activity(
            store_document_activity,
            {
                "document_id": parsed["document_id"],
                "filename": parsed["filename"],
                "num_pages": parsed["num_pages"],
                "chunked": chunked,
            },
            start_to_close_timeout=timedelta(minutes=2),
            retry_policy=_DEFAULT_RETRY,
        )


@workflow.defn
class AnswerQueryWorkflow:
    def __init__(self) -> None:
        self._document_id: str | None = None

    async def _retrieve_and_grade(self, question: str) -> list[dict]:
        chunks = await workflow.execute_activity(
            retrieve_activity,
            {"question": question, "document_id": self._document_id},
            start_to_close_timeout=timedelta(seconds=30),
            retry_policy=_DEFAULT_RETRY,
        )
        if not chunks:
            return []
        return await workflow.execute_activity(
            grade_documents_activity,
            {"question": question, "chunks": chunks},
            start_to_close_timeout=timedelta(seconds=30),
            retry_policy=_DEFAULT_RETRY,
        )

    async def _rewrite(self, question: str) -> str:
        return await workflow.execute_activity(
            rewrite_query_activity,
            question,
            start_to_close_timeout=timedelta(seconds=30),
            retry_policy=_DEFAULT_RETRY,
        )

    @workflow.run
    async def run(self, question: str, document_id: str | None = None) -> dict:
        self._document_id = document_id
        current_question = question
        attempts = 0
        relevant = await self._retrieve_and_grade(current_question)

        # Shared attempts counter gates both loops below, matching RAGState.attempts
        # in the original plan — one retry budget for "nothing relevant" and for
        # "generated but ungrounded", not two independent budgets.
        while not relevant and attempts < MAX_SELF_CORRECTION_ATTEMPTS:
            attempts += 1
            current_question = await self._rewrite(current_question)
            relevant = await self._retrieve_and_grade(current_question)

        if not relevant:
            return {"answer": "I don't know based on the provided documents.", "citations": [], "attempts": attempts}

        while True:
            result = await workflow.execute_activity(
                generate_activity,
                {"question": current_question, "chunks": relevant},
                start_to_close_timeout=timedelta(seconds=60),
                retry_policy=_DEFAULT_RETRY,
            )
            grounded = await workflow.execute_activity(
                grade_generation_activity,
                {"answer": result["answer"], "chunks": relevant},
                start_to_close_timeout=timedelta(seconds=30),
                retry_policy=_DEFAULT_RETRY,
            )

            if grounded or attempts >= MAX_SELF_CORRECTION_ATTEMPTS:
                if not grounded:
                    result["answer"] += (
                        "\n\n(Note: this answer could not be fully verified against "
                        "the source documents.)"
                    )
                return {**result, "attempts": attempts, "grounded": grounded}

            attempts += 1
            current_question = await self._rewrite(current_question)
            relevant = await self._retrieve_and_grade(current_question)
            if not relevant:
                return {"answer": "I don't know based on the provided documents.", "citations": [], "attempts": attempts}
