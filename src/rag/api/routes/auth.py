"""/auth: log in, who am I; /admin/users: user management (Phase 5.1).

    POST /auth/login   form: username=<e-mail>, password=...   -> {access_token, expires_in}
    GET  /auth/me
    GET  /admin/users, POST /admin/users, PATCH /admin/users/{id}      (admin)

Login answers the same 401 for an unknown e-mail, a wrong password and a deactivated account,
after the same amount of hashing work (T2/T5), and is rate-limited per e-mail + client.
"""

from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError

from rag.api.routes.documents import GROUP_PATTERN
from rag.auth.dependencies import Admin, EngineDep, Viewer
from rag.auth.passwords import (
    DUMMY_HASH,
    WeakPasswordError,
    hash_password,
    needs_rehash,
    verify_password,
)
from rag.auth.rate_limit import limiter
from rag.auth.tokens import create_access_token
from rag.config import Settings, get_settings
from rag.db.repositories import users as users_repo

router = APIRouter(tags=["auth"])

Role = Literal["viewer", "editor", "admin"]
Group = Annotated[str, Field(pattern=GROUP_PATTERN)]
Email = Annotated[str, Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=254)]
SettingsDep = Annotated[Settings, Depends(get_settings)]

BAD_LOGIN = HTTPException(
    status.HTTP_401_UNAUTHORIZED,
    "incorrect e-mail or password",
    headers={"WWW-Authenticate": "Bearer"},
)


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class UserOut(BaseModel):
    id: UUID
    email: str
    role: Role
    access_groups: list[str]
    is_active: bool = True


@router.post("/auth/login", response_model=Token)
def login(
    form: Annotated[OAuth2PasswordRequestForm, Depends()],
    request: Request,
    settings: SettingsDep,
    engine: EngineDep,
) -> Token:
    email = users_repo.normalize_email(form.username)
    client = request.client.host if request.client else "unknown"
    limiter.check(f"login:{email}:{client}", settings.rate_limit_login)
    with engine.connect() as conn:
        user = users_repo.get_by_email(conn, email)
    # Always verify a hash, so unknown e-mails take as long as wrong passwords.
    ok = verify_password(user["password_hash"] if user else DUMMY_HASH, form.password)
    if user is None or not ok or not user["is_active"]:
        raise BAD_LOGIN
    if needs_rehash(user["password_hash"]):
        with engine.begin() as conn:
            users_repo.update_user(conn, user["id"], password_hash=hash_password(form.password))
    token, ttl = create_access_token(str(user["id"]), settings)
    return Token(access_token=token, expires_in=ttl)


@router.get("/auth/me", response_model=UserOut)
def me(user: Viewer) -> UserOut:
    return UserOut(id=user.id, email=user.email, role=user.role, access_groups=list(user.groups))


# --- admin ------------------------------------------------------------------------------------


class UserCreate(BaseModel):
    email: Email
    password: str = Field(min_length=1, max_length=256)
    role: Role = "viewer"
    access_groups: list[Group] = Field(default_factory=list, max_length=50)


class UserUpdate(BaseModel):
    role: Role | None = None
    access_groups: list[Group] | None = Field(default=None, max_length=50)
    is_active: bool | None = None
    password: str | None = Field(default=None, max_length=256)


@router.get("/admin/users", response_model=list[UserOut], tags=["admin"])
def list_users(admin: Admin, engine: EngineDep) -> list[UserOut]:
    with engine.connect() as conn:
        return [UserOut(**u) for u in users_repo.list_users(conn)]


@router.post(
    "/admin/users", response_model=UserOut, status_code=status.HTTP_201_CREATED, tags=["admin"]
)
def create_user(body: UserCreate, admin: Admin, engine: EngineDep) -> UserOut:
    try:
        password_hash = hash_password(body.password)
    except WeakPasswordError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
    try:
        with engine.begin() as conn:
            user_id = users_repo.create_user(
                conn, body.email, password_hash, body.role, body.access_groups
            )
    except IntegrityError as e:
        raise HTTPException(status.HTTP_409_CONFLICT, "a user with this e-mail exists") from e
    return UserOut(
        id=user_id,
        email=users_repo.normalize_email(body.email),
        role=body.role,
        access_groups=sorted(set(body.access_groups)),
    )


@router.patch("/admin/users/{user_id}", response_model=UserOut, tags=["admin"])
def update_user(user_id: UUID, body: UserUpdate, admin: Admin, engine: EngineDep) -> UserOut:
    fields = body.model_dump(exclude_none=True)
    if user_id == admin.id and (
        fields.get("is_active") is False or fields.get("role", "admin") != "admin"
    ):
        raise HTTPException(status.HTTP_409_CONFLICT, "admins cannot demote or disable themselves")
    if "password" in fields:
        try:
            fields["password_hash"] = hash_password(fields.pop("password"))
        except WeakPasswordError as e:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
    with engine.begin() as conn:
        if fields and not users_repo.update_user(conn, user_id, **fields):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "user not found")
        row = users_repo.get_by_id(conn, user_id)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "user not found")
    return UserOut(**{k: row[k] for k in UserOut.model_fields})
