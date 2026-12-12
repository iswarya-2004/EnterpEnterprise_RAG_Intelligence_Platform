"""User administration from the command line: creates the first admin (the API can only create
users once an admin exists) and recovers from a lost admin password.

    python -m rag.auth.cli create-user --email admin@example.com --role admin --groups hr,finance
    python -m rag.auth.cli set-password --email admin@example.com
    python -m rag.auth.cli list-users

The password is read from the terminal without echo, or from stdin when piped (scripts, CI):
never from a command-line argument, which would end up in the shell history and process list.
"""

import argparse
import getpass
import re
import sys

from sqlalchemy.exc import IntegrityError

from rag.auth.passwords import WeakPasswordError, check_policy, hash_password
from rag.db.repositories import users as repo
from rag.db.session import get_engine

GROUP_RE = re.compile(r"^[a-z][a-z0-9_-]{1,31}$")
ROLES = ("viewer", "editor", "admin")


def _read_password() -> str:
    if not sys.stdin.isatty():
        return sys.stdin.readline().rstrip("\r\n")
    first = getpass.getpass("Password: ")
    if getpass.getpass("Repeat password: ") != first:
        raise SystemExit("passwords do not match")
    return first


def _password() -> str:
    password = _read_password()
    try:
        check_policy(password)
    except WeakPasswordError as e:
        raise SystemExit(f"weak password: {e}") from None
    return hash_password(password)


def create_user(args: argparse.Namespace) -> None:
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    bad = [g for g in groups if not GROUP_RE.match(g)]
    if bad:
        raise SystemExit(f"invalid access group(s): {bad}")
    password_hash = _password()
    try:
        with get_engine().begin() as conn:
            user_id = repo.create_user(conn, args.email, password_hash, args.role, groups)
    except IntegrityError:
        raise SystemExit(f"a user with e-mail {args.email!r} already exists") from None
    print(f"created {args.role} {repo.normalize_email(args.email)} ({user_id}), groups {groups}")


def set_password(args: argparse.Namespace) -> None:
    password_hash = _password()
    with get_engine().begin() as conn:
        row = repo.get_by_email(conn, args.email)
        if row is None:
            raise SystemExit(f"no user with e-mail {args.email!r}")
        repo.update_user(conn, row["id"], password_hash=password_hash)
    print("password changed")


def list_users(_: argparse.Namespace) -> None:
    with get_engine().connect() as conn:
        for u in repo.list_users(conn):
            state = "" if u["is_active"] else "  (disabled)"
            print(f"{u['id']}  {u['role']:<6}  {u['email']:<40}  {list(u['access_groups'])}{state}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m rag.auth.cli")
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("create-user", help="create a user (the first admin, typically)")
    p.add_argument("--email", required=True)
    p.add_argument("--role", choices=ROLES, required=True)
    p.add_argument("--groups", default="", help="comma-separated access groups")
    p.set_defaults(func=create_user)
    p = sub.add_parser("set-password", help="reset a user's password")
    p.add_argument("--email", required=True)
    p.set_defaults(func=set_password)
    sub.add_parser("list-users").set_defaults(func=list_users)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
