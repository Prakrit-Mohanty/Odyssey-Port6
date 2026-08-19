from openai import OpenAI

from src.config import OPENAI_API_KEY

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client


def is_flagged(text: str) -> bool:
    """Purpose-built moderation check (hate, harassment, self-harm, sexual,
    violence, ...) — deliberately not asking the chat model to self-judge this,
    since a dedicated moderation model is both more reliable and cheaper."""
    response = _get_client().moderations.create(model="omni-moderation-latest", input=text)
    return response.results[0].flagged
