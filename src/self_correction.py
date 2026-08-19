import json

from openai import OpenAI

from src.config import GENERATION_MODEL, OPENAI_API_KEY

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client


def grade_documents(question: str, chunks: list[dict]) -> list[dict]:
    """Cheap relevance check: which retrieved chunks could actually help answer the question."""
    if not chunks:
        return []

    passages = "\n\n".join(f"[{i}] {c['text'][:1000]}" for i, c in enumerate(chunks))
    response = _get_client().chat.completions.create(
        model=GENERATION_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You grade whether retrieved passages are relevant enough to help "
                    "answer a question. Respond ONLY with JSON like "
                    '{"relevant_indices": [0, 2]}. Include an index only if that '
                    "passage could help answer the question."
                ),
            },
            {"role": "user", "content": f"Question: {question}\n\nPassages:\n{passages}"},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    try:
        indices = json.loads(response.choices[0].message.content).get("relevant_indices", [])
    except (json.JSONDecodeError, AttributeError):
        # Fail open on a grading hiccup — better to pass everything through to
        # generation than to falsely report "I don't know" on a parse error.
        indices = list(range(len(chunks)))
    return [chunks[i] for i in indices if isinstance(i, int) and 0 <= i < len(chunks)]


def rewrite_query(question: str) -> str:
    response = _get_client().chat.completions.create(
        model=GENERATION_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Rewrite the user's question to be clearer and more specific for "
                    "semantic search retrieval — expand acronyms, resolve vague "
                    "phrasing. Return ONLY the rewritten question, no explanation."
                ),
            },
            {"role": "user", "content": question},
        ],
        temperature=0,
    )
    return response.choices[0].message.content.strip()


def grade_generation(answer: str, chunks: list[dict]) -> bool:
    """Groundedness check: is the answer actually supported by the cited chunks."""
    context = "\n\n".join(c["text"] for c in chunks)
    response = _get_client().chat.completions.create(
        model=GENERATION_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You check whether an answer is fully supported by the given "
                    'context. Respond ONLY with JSON like {"grounded": true} or '
                    '{"grounded": false}.'
                ),
            },
            {"role": "user", "content": f"Context:\n{context}\n\nAnswer:\n{answer}"},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    try:
        return bool(json.loads(response.choices[0].message.content).get("grounded", False))
    except (json.JSONDecodeError, AttributeError):
        # Fail open here too — don't get stuck retrying forever on a grading hiccup.
        return True
