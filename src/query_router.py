import json

from openai import OpenAI

from src import employee_store, self_correction
from src.config import GENERATION_MODEL, OPENAI_API_KEY
from src.rag_chain import build_context, format_citations
from src.retriever import hierarchical_retrieve

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client


# Section 4.3's RBAC table. `is_self` means the requester is asking about their
# own record. Everyone can view their own salary; hr_admin can view anyone's;
# managers cannot view a report's salary (that's HR-only, not manager-only).
_RBAC = {
    "leave": lambda role, is_self: is_self or role in ("manager", "hr_admin"),
    "role_info": lambda role, is_self: is_self or role in ("manager", "hr_admin"),
    "salary": lambda role, is_self: role == "hr_admin" or is_self,
}


def classify_query(question: str) -> str:
    response = _get_client().chat.completions.create(
        model=GENERATION_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Classify the question into exactly one category:\n"
                    "- invalid: gibberish, random keystrokes, or too vague/"
                    "incomplete to be an answerable question at all (e.g. "
                    "'wdwad', 'asdf', a lone punctuation mark)\n"
                    "- general: about company-wide policy documents or processes, "
                    "NOT tied to any one specific employee's own record\n"
                    "- leave: about a leave/vacation balance, history, or why a "
                    "leave request was approved/revoked\n"
                    "- role_info: about ANY other fact from a specific employee's "
                    "own personal record — job title, team, department, manager, "
                    "employee ID, date of joining, work location, band, or "
                    "anything else that is about one particular person rather "
                    "than company policy in general\n"
                    "- salary: about compensation/pay/CTC\n"
                    "If the question uses 'I'/'my'/'me' or names a specific "
                    "employee and isn't about leave or salary, it's role_info, "
                    "not general. Only use 'invalid' when the text genuinely "
                    "isn't a question a person could mean anything by — a short "
                    "or informally worded real question is still valid.\n"
                    'Respond ONLY with JSON like {"category": "general"}.'
                ),
            },
            {"role": "user", "content": question},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    try:
        category = json.loads(response.choices[0].message.content).get("category", "general")
    except (json.JSONDecodeError, AttributeError):
        category = "general"
    valid_categories = ("invalid", "general", "leave", "role_info", "salary")
    return category if category in valid_categories else "general"


def resolve_target_employee(question: str, requester_id: str) -> str:
    """Default to the requester's own record; switch only if the question names
    someone else by first or full name."""
    question_lower = question.lower()
    for employee in employee_store.list_employees():
        if employee["id"] == requester_id:
            continue
        first_name = employee["name"].split()[0].lower()
        if first_name in question_lower or employee["name"].lower() in question_lower:
            return employee["id"]
    return requester_id


def _personal_context_and_citations(
    category: str, target_id: str, question: str, document_id: str | None = None
) -> tuple[str, list[str]]:
    profile = employee_store.get_profile(target_id)

    if category == "leave":
        data = {
            "leave_balance": employee_store.get_leave_balance(target_id),
            "leave_history": employee_store.get_leave_history(target_id),
        }
        field = "leave_balance and leave_history"
    elif category == "role_info":
        data = {"profile": profile}
        field = "profile"
    else:  # salary
        data = {"salary": employee_store.get_salary(target_id)}
        field = "salary"

    context_parts = [f"Employee record for {profile['name']} ({field}):\n{json.dumps(data)}"]
    citations = [f"HR system — {profile['name']}'s profile, field: {field}"]

    # The Postgres profile only covers a fixed set of fields (role, department,
    # leave, salary). Anything else about an employee — band, employee ID, CTC,
    # policy limits behind a "why" question — may only exist in an ingested
    # PDF. Always attempt a best-effort RAG merge, not just for "leave", so
    # role_info/salary questions aren't silently blind to document content.
    # Anchor the retrieval query with the target's actual name — the original
    # question is often first-person ("what band am I in?"), and an embedding
    # has no way to resolve "I" to a specific employee, so without this it can
    # just as easily retrieve a different employee's matching-topic record.
    document_query = f"{profile['name']}: {question}"
    raw_chunks = hierarchical_retrieve(document_query, document_id=document_id)
    policy_chunks = self_correction.grade_documents(document_query, raw_chunks) if raw_chunks else []
    if policy_chunks:
        context_parts.append(f"Relevant document context:\n{build_context(policy_chunks)}")
        citations.extend(format_citations(policy_chunks))

    return "\n\n".join(context_parts), citations


def answer_personal_query(
    category: str, question: str, requester: dict, document_id: str | None = None
) -> dict:
    target_id = resolve_target_employee(question, requester["sub"])
    is_self = target_id == requester["sub"]

    if not _RBAC[category](requester["role"], is_self):
        return {"answer": "You're not authorized to view that.", "citations": [], "authorized": False}

    context, citations = _personal_context_and_citations(category, target_id, question, document_id)
    response = _get_client().chat.completions.create(
        model=GENERATION_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are SmartDoc, an HR assistant. Answer ONLY using the "
                    "provided employee record data and policy context. Be specific "
                    "about numbers (limits, days used, dates). Do not guess."
                ),
            },
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        temperature=0,
    )
    answer = response.choices[0].message.content.strip()
    return {"answer": answer, "citations": citations, "authorized": True}
