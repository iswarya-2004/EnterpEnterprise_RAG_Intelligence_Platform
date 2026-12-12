"""JWT access tokens (threat T5).

- One algorithm, fixed in code: HS256. The token's own "alg" header is never trusted, so
  "alg": "none" and RS256/HS256 confusion are rejected by PyJWT (algorithms=[...]).
- Short-lived (JWT_TTL_MINUTES, default 30), with exp, iat, iss, aud, sub and jti all required.
- The token carries only who you are (sub = user id). Role and groups are read from the
  database on every request, so revoking access does not wait for the token to expire.
"""

import logging
import secrets
import time
import uuid
from functools import lru_cache

import jwt

from rag.config import Settings

log = logging.getLogger(__name__)

ALGORITHM = "HS256"
AUDIENCE = "rag-api"
REQUIRED_CLAIMS = ["exp", "iat", "iss", "aud", "sub", "jti"]


class InvalidTokenError(Exception):
    pass


@lru_cache
def _ephemeral_secret() -> str:
    log.warning("JWT_SECRET is not set: using a random per-process key (dev only)")
    return secrets.token_urlsafe(48)


def signing_key(settings: Settings) -> str:
    if settings.jwt_secret is not None:
        return settings.jwt_secret.get_secret_value()
    if settings.environment == "prod":  # also enforced by Settings validation
        raise RuntimeError("JWT_SECRET is required in prod")
    return _ephemeral_secret()


def create_access_token(user_id: str, settings: Settings) -> tuple[str, int]:
    """(token, lifetime in seconds)."""
    now = int(time.time())
    ttl = settings.jwt_ttl_minutes * 60
    claims = {
        "sub": str(user_id),
        "iat": now,
        "exp": now + ttl,
        "iss": settings.jwt_issuer,
        "aud": AUDIENCE,
        "jti": uuid.uuid4().hex,
    }
    return jwt.encode(claims, signing_key(settings), algorithm=ALGORITHM), ttl


def decode_access_token(token: str, settings: Settings) -> str:
    """The user id, or InvalidTokenError for anything wrong (expired, tampered, wrong alg...)."""
    try:
        claims = jwt.decode(
            token,
            signing_key(settings),
            algorithms=[ALGORITHM],
            audience=AUDIENCE,
            issuer=settings.jwt_issuer,
            options={"require": REQUIRED_CLAIMS},
            leeway=10,
        )
    except jwt.PyJWTError as e:
        raise InvalidTokenError(type(e).__name__) from e
    try:
        return str(uuid.UUID(claims["sub"]))
    except (ValueError, TypeError) as e:
        raise InvalidTokenError("bad subject") from e
