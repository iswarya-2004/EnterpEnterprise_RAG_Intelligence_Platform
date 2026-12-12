"""Data access for users (Phase 5.1)."""

from uuid import UUID

from sqlalchemy import Connection, func, insert, select, update

from rag.db.models import users

PUBLIC_COLUMNS = [
    users.c.id,
    users.c.email,
    users.c.role,
    users.c.access_groups,
    users.c.is_active,
    users.c.created_at,
]


def normalize_email(email: str) -> str:
    return email.strip().lower()


def create_user(
    conn: Connection, email: str, password_hash: str, role: str, access_groups: list[str]
) -> UUID:
    return conn.execute(
        insert(users)
        .values(
            email=normalize_email(email),
            password_hash=password_hash,
            role=role,
            access_groups=sorted(set(access_groups)),
        )
        .returning(users.c.id)
    ).scalar_one()


def get_by_email(conn: Connection, email: str):
    q = select(users).where(users.c.email == normalize_email(email))
    return conn.execute(q).mappings().first()


def get_by_id(conn: Connection, user_id: UUID | str):
    return conn.execute(select(users).where(users.c.id == user_id)).mappings().first()


def list_users(conn: Connection):
    return list(conn.execute(select(*PUBLIC_COLUMNS).order_by(users.c.email)).mappings())


def update_user(conn: Connection, user_id: UUID, **fields) -> bool:
    if "access_groups" in fields:
        fields["access_groups"] = sorted(set(fields["access_groups"]))
    result = conn.execute(
        update(users).where(users.c.id == user_id).values(**fields, updated_at=func.now())
    )
    return result.rowcount == 1
