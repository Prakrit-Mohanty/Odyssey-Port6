import datetime

from sqlalchemy import JSON, Column, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Session

from src.employee_store import Base, get_engine


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    employee_id = Column(String, ForeignKey("employees.id"), nullable=False)
    role = Column(String, nullable=False)  # user | assistant
    content = Column(Text, nullable=False)
    citations = Column(JSON, nullable=False, default=list)
    category = Column(String, nullable=True)
    created_at = Column(DateTime, nullable=False)


def log_message(
    employee_id: str,
    role: str,
    content: str,
    citations: list[str] | None = None,
    category: str | None = None,
) -> None:
    with Session(get_engine()) as session:
        session.add(
            ChatMessage(
                employee_id=employee_id,
                role=role,
                content=content,
                citations=citations or [],
                category=category,
                created_at=datetime.datetime.utcnow(),
            )
        )
        session.commit()


def get_history(employee_id: str, limit: int = 200) -> list[dict]:
    with Session(get_engine()) as session:
        rows = (
            session.query(ChatMessage)
            .filter(ChatMessage.employee_id == employee_id)
            .order_by(ChatMessage.created_at.asc())
            .limit(limit)
            .all()
        )
        return [
            {
                "role": row.role,
                "content": row.content,
                "citations": row.citations or [],
                "category": row.category,
                "created_at": row.created_at.isoformat(),
            }
            for row in rows
        ]
