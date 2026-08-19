import datetime

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src import employee_store
from src.config import DEMO_CREDENTIALS, JWT_ALGORITHM, JWT_EXPIRY_MINUTES, JWT_SECRET

_security = HTTPBearer()


def login(user_id: str, password: str) -> str:
    """Verify the demo password before issuing a token — picking a persona from
    a list is not the same as logging in as it."""
    if DEMO_CREDENTIALS.get(user_id) != password:
        raise PermissionError("Invalid username or password")
    return issue_token(user_id)


def issue_token(user_id: str) -> str:
    profile = employee_store.get_profile(user_id)
    if not profile:
        raise ValueError(f"Unknown persona: {user_id}")

    now = datetime.datetime.now(datetime.timezone.utc)
    claims = {
        "sub": profile["id"],
        "name": profile["name"],
        "role": profile["role"],
        "department": profile["department"],
        "iat": now,
        "exp": now + datetime.timedelta(minutes=JWT_EXPIRY_MINUTES),
    }
    return jwt.encode(claims, JWT_SECRET, algorithm=JWT_ALGORITHM)


def verify_token(token: str) -> dict:
    return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])


def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(_security)) -> dict:
    try:
        return verify_token(credentials.credentials)
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")
