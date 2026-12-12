"""Password hashing with Argon2id (threat T5).

argon2-cffi's defaults follow RFC 9106's recommended profile. Hashes carry their parameters,
so raising the cost later only needs `needs_rehash` + re-hash at the next successful login.
"""

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

MIN_LENGTH = 12
MAX_LENGTH = 256  # hashing cost must not be a denial-of-service lever

_hasher = PasswordHasher()
# Verified against when the e-mail is unknown, so "no such user" and "wrong password" take the
# same time and cannot be told apart (T2/T5).
DUMMY_HASH = _hasher.hash("not-a-real-password-used-for-timing-only")


class WeakPasswordError(ValueError):
    pass


def check_policy(password: str) -> None:
    if len(password) < MIN_LENGTH:
        raise WeakPasswordError(f"password must be at least {MIN_LENGTH} characters")
    if len(password) > MAX_LENGTH:
        raise WeakPasswordError(f"password must be at most {MAX_LENGTH} characters")
    if password.strip() != password or len(set(password)) < 5:
        raise WeakPasswordError("password is too simple")


def hash_password(password: str) -> str:
    check_policy(password)
    return _hasher.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    if len(password) > MAX_LENGTH:
        return False
    try:
        return _hasher.verify(password_hash, password)
    except (VerificationError, InvalidHashError):
        return False


def needs_rehash(password_hash: str) -> bool:
    return _hasher.check_needs_rehash(password_hash)
