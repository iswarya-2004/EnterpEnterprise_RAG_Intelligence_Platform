"""Who is calling, and may they do this? (Phase 5.1/5.2, threats T5/T6)

Every protected route declares ONE dependency, e.g.

    user: Annotated[CurrentUser, Depends(require_role("editor"))]

which (1) verifies the bearer token, (2) loads the user from the database (role, groups,
active flag: never from the token), (3) checks the role. Group checks on a specific document
are then `user.can_access(doc["access_group"])`, answered with 404 when false, the same as a
missing document (T2: no way to learn that a document exists in another group).

Roles are cumulative: viewer (ask, read documents in own groups) < editor (+ upload, re-ingest,
delete in own groups) < admin (+ manage users, release quarantined documents). An admin is
still limited to their own groups for documents and answers: least privilege.
"""

from dataclasses import dataclass
from typing import Annotated
from uuid import UUID

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import Engine

from rag.auth.tokens import InvalidTokenError, decode_access_token
from rag.config import Settings, get_settings
from rag.db.repositories import users as users_repo
from rag.db.session import get_engine

ROLE_RANK = {"viewer": 1, "editor": 2, "admin": 3}

EngineDep = Annotated[Engine, Depends(get_engine)]

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login", auto_error=False)

UNAUTHORIZED = HTTPException(
    status.HTTP_401_UNAUTHORIZED,
    "not authenticated",
    headers={"WWW-Authenticate": "Bearer"},
)


@dataclass(frozen=True)
class CurrentUser:
    id: UUID
    email: str
    role: str
    groups: tuple[str, ...]

    def has_role(self, role: str) -> bool:
        return ROLE_RANK[self.role] >= ROLE_RANK[role]

    def can_access(self, group: str) -> bool:
        return group in self.groups


def get_current_user(
    token: Annotated[str | None, Depends(oauth2_scheme)],
    settings: Annotated[Settings, Depends(get_settings)],
    engine: EngineDep,
) -> CurrentUser:
    if not token:
        raise UNAUTHORIZED
    try:
        user_id = decode_access_token(token, settings)
    except InvalidTokenError:
        raise UNAUTHORIZED from None
    with engine.connect() as conn:
        row = users_repo.get_by_id(conn, user_id)
    if row is None or not row["is_active"]:
        raise UNAUTHORIZED
    return CurrentUser(row["id"], row["email"], row["role"], tuple(row["access_groups"]))


def require_role(role: str):
    if role not in ROLE_RANK:
        raise ValueError(f"unknown role {role!r}")

    def dependency(user: Annotated[CurrentUser, Depends(get_current_user)]) -> CurrentUser:
        if not user.has_role(role):
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"requires role {role}")
        return user

    dependency.__name__ = f"require_{role}"
    return dependency


Viewer = Annotated[CurrentUser, Depends(require_role("viewer"))]
Editor = Annotated[CurrentUser, Depends(require_role("editor"))]
Admin = Annotated[CurrentUser, Depends(require_role("admin"))]
