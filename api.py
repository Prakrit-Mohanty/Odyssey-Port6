from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel

from src import chat_history
from src.auth import get_current_user, login as auth_login
from src.employee_store import init_db
from src.guardrails import is_flagged
from src.query_client import answer_question as answer_general_question
from src.query_router import answer_personal_query, classify_query

app = FastAPI(title="SmartDoc API")


@app.on_event("startup")
def _on_startup():
    init_db()


class LoginRequest(BaseModel):
    user_id: str
    password: str


class LoginResponse(BaseModel):
    access_token: str


class QueryRequest(BaseModel):
    question: str
    document_id: str | None = None


@app.post("/auth/login", response_model=LoginResponse)
def login(request: LoginRequest):
    try:
        return {"access_token": auth_login(request.user_id, request.password)}
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/query")
def query(request: QueryRequest, user: dict = Depends(get_current_user)):
    # Guardrails run before classification/retrieval touch anything — an
    # inappropriate or nonsensical question shouldn't cost a retrieval pass,
    # a self-correction retry budget, or a chance of the model improvising.
    if is_flagged(request.question):
        category = "blocked"
        result = {
            "answer": "This question can't be answered — it violates content guidelines. Please rephrase it.",
            "citations": [],
        }
    else:
        category = classify_query(request.question)
        if category == "invalid":
            result = {
                "answer": "That doesn't look like a valid question — could you rephrase it?",
                "citations": [],
            }
        elif category == "general":
            result = answer_general_question(request.question, request.document_id)
        else:
            result = answer_personal_query(category, request.question, user, request.document_id)

    chat_history.log_message(user["sub"], "user", request.question)
    chat_history.log_message(
        user["sub"], "assistant", result["answer"], result.get("citations"), category
    )
    return {"category": category, **result}


@app.get("/history")
def history(user: dict = Depends(get_current_user)):
    return {"messages": chat_history.get_history(user["sub"])}
