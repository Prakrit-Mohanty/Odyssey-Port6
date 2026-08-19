import datetime
import json

from sqlalchemy import Column, Date, DateTime, ForeignKey, Integer, Numeric, String, create_engine
from sqlalchemy.orm import Session, declarative_base, relationship

from src.config import (
    DEFAULT_ANNUAL_LEAVE_LIMIT,
    POLICY_ANNUAL_LEAVE_LIMITS,
    POSTGRES_URL,
    SEED_PROFILES_PATH,
)

Base = declarative_base()


class Employee(Base):
    __tablename__ = "employees"

    id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    role = Column(String, nullable=False)  # employee | manager | hr_admin
    job_title = Column(String, nullable=False)
    department = Column(String, nullable=False)
    manager_id = Column(String, ForeignKey("employees.id"), nullable=True)
    salary = Column(Numeric, nullable=False)
    leave_used = Column(Integer, nullable=False, default=0)

    leave_requests = relationship(
        "LeaveRequest",
        back_populates="employee",
        order_by="LeaveRequest.requested_at",
        cascade="all, delete-orphan",
    )


class LeaveRequest(Base):
    __tablename__ = "leave_requests"

    id = Column(Integer, primary_key=True, autoincrement=True)
    employee_id = Column(String, ForeignKey("employees.id"), nullable=False)
    start_date = Column(Date, nullable=False)
    end_date = Column(Date, nullable=False)
    leave_type = Column(String, nullable=False)
    status = Column(String, nullable=False)  # approved | revoked
    reason = Column(String, nullable=False)
    requested_at = Column(DateTime, nullable=False)

    employee = relationship("Employee", back_populates="leave_requests")


_engine = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = create_engine(POSTGRES_URL)
    return _engine


def init_db() -> None:
    Base.metadata.create_all(get_engine())


def get_policy_limit(role: str) -> int:
    return POLICY_ANNUAL_LEAVE_LIMITS.get(role, DEFAULT_ANNUAL_LEAVE_LIMIT)


def seed_from_file(path: str = SEED_PROFILES_PATH) -> int:
    with open(path) as f:
        personas = json.load(f)

    with Session(get_engine()) as session:
        # Clear manager_id links first so deleting a manager row doesn't hit the
        # self-referential FK before its reports are cleared too.
        for persona in personas:
            existing = session.get(Employee, persona["user_id"])
            if existing:
                existing.manager_id = None
        session.flush()

        for persona in personas:
            existing = session.get(Employee, persona["user_id"])
            if existing:
                session.delete(existing)
        session.flush()

        # Insert without manager_id first, then wire up manager links in a second
        # pass — seed order doesn't guarantee a manager row exists before its reports.
        for persona in personas:
            session.add(
                Employee(
                    id=persona["user_id"],
                    name=persona["name"],
                    role=persona["role"],
                    job_title=persona["job_title"],
                    department=persona["department"],
                    manager_id=None,
                    salary=persona["salary"],
                    leave_used=persona.get("leave_used", 0),
                )
            )
        session.flush()

        for persona in personas:
            if persona.get("manager_id"):
                session.get(Employee, persona["user_id"]).manager_id = persona["manager_id"]
        session.flush()

        for persona in personas:
            for entry in persona.get("leave_history", []):
                session.add(
                    LeaveRequest(
                        employee_id=persona["user_id"],
                        start_date=datetime.date.fromisoformat(entry["start_date"]),
                        end_date=datetime.date.fromisoformat(entry["end_date"]),
                        leave_type=entry["leave_type"],
                        status=entry["status"],
                        reason=entry["reason"],
                        requested_at=datetime.datetime.fromisoformat(entry["requested_at"]),
                    )
                )
        session.commit()
        return len(personas)


def list_employees() -> list[dict]:
    with Session(get_engine()) as session:
        return [
            {"id": e.id, "name": e.name, "role": e.role}
            for e in session.query(Employee).all()
        ]


def get_profile(employee_id: str) -> dict | None:
    with Session(get_engine()) as session:
        employee = session.get(Employee, employee_id)
        if not employee:
            return None
        return {
            "id": employee.id,
            "name": employee.name,
            "role": employee.role,
            "job_title": employee.job_title,
            "department": employee.department,
            "manager_id": employee.manager_id,
        }


def get_leave_balance(employee_id: str) -> dict | None:
    with Session(get_engine()) as session:
        employee = session.get(Employee, employee_id)
        if not employee:
            return None
        limit = get_policy_limit(employee.role)
        return {
            "annual_limit": limit,
            "used": employee.leave_used,
            "remaining": limit - employee.leave_used,
        }


def get_salary(employee_id: str) -> float | None:
    with Session(get_engine()) as session:
        employee = session.get(Employee, employee_id)
        return float(employee.salary) if employee else None


def get_leave_history(employee_id: str) -> list[dict]:
    with Session(get_engine()) as session:
        employee = session.get(Employee, employee_id)
        if not employee:
            return []
        return [
            {
                "start_date": lr.start_date.isoformat(),
                "end_date": lr.end_date.isoformat(),
                "leave_type": lr.leave_type,
                "status": lr.status,
                "reason": lr.reason,
            }
            for lr in employee.leave_requests
        ]


def submit_leave_request(employee_id: str, start_date: str, end_date: str, leave_type: str) -> dict:
    start = datetime.date.fromisoformat(start_date)
    end = datetime.date.fromisoformat(end_date)
    requested_days = (end - start).days + 1

    with Session(get_engine()) as session:
        employee = session.get(Employee, employee_id)
        if not employee:
            raise ValueError(f"Unknown employee_id: {employee_id}")

        limit = get_policy_limit(employee.role)
        projected_used = employee.leave_used + requested_days

        if projected_used > limit:
            status = "revoked"
            reason = (
                f"Requesting {requested_days} day(s) would bring total usage to "
                f"{projected_used}, exceeding the annual limit of {limit}."
            )
        else:
            status = "approved"
            employee.leave_used = projected_used
            reason = f"Within annual limit ({projected_used}/{limit} days used)."

        session.add(
            LeaveRequest(
                employee_id=employee_id,
                start_date=start,
                end_date=end,
                leave_type=leave_type,
                status=status,
                reason=reason,
                requested_at=datetime.datetime.utcnow(),
            )
        )
        session.commit()

        return {
            "status": status,
            "reason": reason,
            "leave_used": employee.leave_used,
            "annual_limit": limit,
        }


if __name__ == "__main__":
    from src import chat_history  # noqa: F401 — registers ChatMessage before create_all

    init_db()
    count = seed_from_file()
    print(f"Seeded {count} employee profiles into {POSTGRES_URL}")
