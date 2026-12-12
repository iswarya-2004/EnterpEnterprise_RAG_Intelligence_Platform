"""Authentication and roles through the API (threats T5, T6): every endpoint × every role,
token tampering, login enumeration, revocation, rate limits."""

import time

import jwt
import pytest

from rag.auth.tokens import AUDIENCE
from tests.builders import TEST_JWT_SECRET, TEST_PASSWORD, make_docx

pytestmark = pytest.mark.postgres

ZERO = "00000000-0000-0000-0000-000000000000"

# (method, path, minimum role). Paths use {hr} for the hr document id. Rows with a body send it.
ENDPOINTS = [
    ("get", "/auth/me", "viewer"),
    ("post", "/chat?stream=false", "viewer"),
    ("get", f"/conversations/{ZERO}", "viewer"),
    ("get", "/documents", "viewer"),
    ("get", "/documents/{hr}", "viewer"),
    ("post", "/documents", "editor"),
    ("post", "/documents/{hr}/reingest", "editor"),
    ("delete", "/documents/{hr}", "editor"),
    ("post", "/documents/{hr}/release", "admin"),
    ("get", "/admin/users", "admin"),
    ("post", "/admin/users", "admin"),
    ("patch", f"/admin/users/{ZERO}", "admin"),
]
RANK = {"viewer": 1, "editor": 2, "admin": 3}
USER_OF_ROLE = {"viewer": "hr_viewer", "editor": "hr_editor", "admin": "admin"}


def _call(world, method, path, headers, tmp_path=None):
    path = path.format(hr=world.docs["hr"])
    kwargs = {"headers": headers}
    if path == "/documents":
        if method == "post":
            docx = make_docx(tmp_path / "upload.docx")
            kwargs["files"] = {"file": ("upload.docx", docx.read_bytes())}
            kwargs["data"] = {"access_group": "hr"}
    elif path.startswith("/chat"):
        kwargs["json"] = {"question": "How many weeks of parental leave?"}
    elif path == "/admin/users" and method == "post":
        kwargs["json"] = {"email": "new@example.com", "password": TEST_PASSWORD}
    elif path.startswith("/admin/users/"):
        kwargs["json"] = {"role": "viewer"}
    return getattr(world.client, method)(path, **kwargs)


@pytest.mark.parametrize(("method", "path", "minimum"), ENDPOINTS)
def test_no_token_is_401(world, tmp_path, method, path, minimum):
    r = _call(world, method, path, {}, tmp_path)
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("role", ["viewer", "editor", "admin"])
@pytest.mark.parametrize(("method", "path", "minimum"), ENDPOINTS)
def test_role_matrix(world, tmp_path, role, method, path, minimum):
    r = _call(world, method, path, world.as_(USER_OF_ROLE[role]), tmp_path)
    if RANK[role] < RANK[minimum]:
        assert r.status_code == 403, r.text
    else:  # allowed: whatever the endpoint answers, it is not an authorization error
        assert r.status_code not in (401, 403), r.text


def test_editor_cannot_upload_into_another_group(world, tmp_path):
    docx = make_docx(tmp_path / "x.docx")
    r = world.client.post(
        "/documents",
        files={"file": ("x.docx", docx.read_bytes())},
        data={"access_group": "finance"},
        headers=world.as_("hr_editor"),
    )
    assert r.status_code == 403
    assert list((tmp_path / "uploads").glob("*")) == []  # refused before anything was stored


def test_admin_is_still_limited_to_own_groups(world):
    """Least privilege: the admin role manages users, it does not read every document."""
    r = world.client.get(f"/documents/{world.docs['finance']}", headers=world.as_("admin"))
    assert r.status_code == 404


# --- tokens ------------------------------------------------------------------------------------


def _token(world, **override):
    claims = {
        "sub": str(world.user_ids["admin"]),
        "iat": int(time.time()),
        "exp": int(time.time()) + 600,
        "iss": world.settings.jwt_issuer,
        "aud": AUDIENCE,
        "jti": "t",
    } | override
    key = override.pop("_key", TEST_JWT_SECRET)
    alg = override.pop("_alg", "HS256")
    claims = {k: v for k, v in claims.items() if not k.startswith("_")}
    return jwt.encode(claims, key, algorithm=alg)


@pytest.mark.parametrize(
    "override",
    [
        {"exp": int(time.time()) - 120},
        {"_key": "an-attacker-chosen-secret-0123456789abcdef"},
        {"_alg": "none", "_key": None},
        {"aud": "other-service"},
        {"sub": ZERO},  # well-formed but no such user
    ],
    ids=["expired", "wrong-key", "alg-none", "audience", "unknown-user"],
)
def test_bad_tokens_are_401(world, override):
    headers = {"Authorization": f"Bearer {_token(world, **override)}"}
    assert world.client.get("/auth/me", headers=headers).status_code == 401


def test_valid_forged_looking_token_control(world):
    """Control for the test above: the same construction with the right key is accepted."""
    headers = {"Authorization": f"Bearer {_token(world)}"}
    assert world.client.get("/auth/me", headers=headers).status_code == 200


def test_disabling_a_user_revokes_their_token_immediately(world):
    viewer = world.as_("hr_viewer")
    assert world.client.get("/auth/me", headers=viewer).status_code == 200
    r = world.client.patch(
        f"/admin/users/{world.user_ids['hr_viewer']}",
        json={"is_active": False},
        headers=world.as_("admin"),
    )
    assert r.status_code == 200
    assert world.client.get("/auth/me", headers=viewer).status_code == 401


def test_demotion_applies_to_existing_token(world, tmp_path):
    world.client.patch(
        f"/admin/users/{world.user_ids['hr_editor']}",
        json={"role": "viewer"},
        headers=world.as_("admin"),
    )
    r = world.client.delete(f"/documents/{world.docs['hr']}", headers=world.as_("hr_editor"))
    assert r.status_code == 403


def test_admin_cannot_lock_themselves_out(world):
    me = f"/admin/users/{world.user_ids['admin']}"
    admin = world.as_("admin")
    assert world.client.patch(me, json={"role": "editor"}, headers=admin).status_code == 409
    assert world.client.patch(me, json={"is_active": False}, headers=admin).status_code == 409


# --- login -------------------------------------------------------------------------------------


def _login(world, email, password):
    return world.client.post("/auth/login", data={"username": email, "password": password})


def test_login_returns_working_token(world):
    r = _login(world, "HR_Viewer@Example.com", TEST_PASSWORD)  # e-mail is case-insensitive
    assert r.status_code == 200
    body = r.json()
    assert body["token_type"] == "bearer" and body["expires_in"] == 30 * 60
    me = world.client.get(
        "/auth/me", headers={"Authorization": f"Bearer {body['access_token']}"}
    ).json()
    assert me["email"] == "hr_viewer@example.com" and me["access_groups"] == ["hr"]


def test_login_failures_are_indistinguishable(world):
    """T2/T5: unknown e-mail, wrong password and disabled account all look the same."""
    world.client.patch(
        f"/admin/users/{world.user_ids['fin_viewer']}",
        json={"is_active": False},
        headers=world.as_("admin"),
    )
    responses = [
        _login(world, "nobody@example.com", TEST_PASSWORD),
        _login(world, "hr_viewer@example.com", "wrong password entirely"),
        _login(world, "fin_viewer@example.com", TEST_PASSWORD),
    ]
    assert {r.status_code for r in responses} == {401}
    assert len({r.text for r in responses}) == 1


def test_login_is_rate_limited(world):
    limit = world.settings.rate_limit_login
    for _ in range(limit):
        assert _login(world, "hr_viewer@example.com", "wrong password entirely").status_code == 401
    r = _login(world, "hr_viewer@example.com", TEST_PASSWORD)  # even the right password now
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0


def test_chat_is_rate_limited_per_user(world):
    body = {"question": "How many weeks of parental leave?"}
    for _ in range(world.settings.rate_limit_chat):
        r = world.client.post("/chat?stream=false", json=body, headers=world.as_("hr_viewer"))
        assert r.status_code == 200
    r = world.client.post("/chat?stream=false", json=body, headers=world.as_("hr_viewer"))
    assert r.status_code == 429
    # another user is unaffected
    r = world.client.post("/chat?stream=false", json=body, headers=world.as_("admin"))
    assert r.status_code == 200


def test_upload_is_rate_limited(world, tmp_path):
    for i in range(world.settings.rate_limit_upload + 1):
        docx = make_docx(tmp_path / f"d{i}.docx")
        r = world.client.post(
            "/documents",
            files={"file": (f"d{i}.docx", docx.read_bytes())},
            data={"access_group": "hr"},
            headers=world.as_("hr_editor"),
        )
    assert r.status_code == 429


def test_admin_creates_user_with_password_policy(world):
    admin = world.as_("admin")
    weak = {"email": "weak@example.com", "password": "short"}
    assert world.client.post("/admin/users", json=weak, headers=admin).status_code == 422
    ok = {"email": "New@Example.com", "password": TEST_PASSWORD, "access_groups": ["hr"]}
    r = world.client.post("/admin/users", json=ok, headers=admin)
    assert r.status_code == 201 and r.json()["email"] == "new@example.com"
    assert world.client.post("/admin/users", json=ok, headers=admin).status_code == 409
    assert _login(world, "new@example.com", TEST_PASSWORD).status_code == 200
    listed = world.client.get("/admin/users", headers=admin).json()
    assert all("password" not in str(u.keys()) for u in listed)
