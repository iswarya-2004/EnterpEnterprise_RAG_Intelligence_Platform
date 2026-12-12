# Authentication, permissions and security (Phase 5)

What protects whom, and the test that proves each claim. The threats (T1–T13) are defined in
[problem.md](problem.md#threat-model); this page covers T1–T8 and T10 as built in Phase 5.

## Users, roles and groups

| Role | Can |
|---|---|
| `viewer` | ask questions (`/chat`), read own conversations, list and open documents in own groups |
| `editor` | + upload, re-ingest and delete documents in own groups |
| `admin` | + manage users (`/admin/users`), release quarantined documents in own groups |

- Roles are cumulative. **Groups are separate from roles**: an admin of `hr` cannot read
  `finance` documents. Managing users and reading documents are different privileges.
- A user with no groups can log in but `/chat` answers 403 without calling a model.
- The first admin is created from the command line (the API can only create users once an
  admin exists). The password is prompted, or read from stdin, never from an argument:

  ```bash
  python -m rag.auth.cli create-user --email admin@example.com --role admin --groups hr,finance
  python -m rag.auth.cli set-password --email admin@example.com     # lost password
  python -m rag.auth.cli list-users
  ```

## Authentication (T5)

| Decision | Why |
|---|---|
| Argon2id (`argon2-cffi` defaults, RFC 9106 profile); hashes re-hashed at login if parameters change | memory-hard: brute-forcing a leaked hash is expensive |
| Passwords 12–256 characters, not trivially repetitive | long passphrases; the upper bound stops hashing being a DoS lever |
| JWT, HS256 fixed in code, `aud`, `iss`, `exp`, `iat`, `sub`, `jti` all required, 10 s leeway | the token's own `alg` header is never trusted (`alg: none` and key confusion rejected) |
| 30-minute tokens, no refresh tokens in v1 | short exposure if a token leaks; log in again |
| The token holds only the user id. Role, groups and the active flag are **read from the database on every request** | disabling a user, removing a group or demoting a role applies to the next request, not when the token expires |
| `JWT_SECRET` ≥ 32 characters, required in prod (startup fails without it); dev without it uses a random per-process key | no default secret can ship |
| Login: one 401 for unknown e-mail, wrong password, disabled account; a dummy hash is verified for unknown e-mails | the response and the time taken do not reveal which accounts exist (T2) |

Swagger UI (`/docs`) has an **Authorize** button that uses `/auth/login`.

## Access groups enforced in SQL (T1)

The user's groups are passed into **both** retrievers' `WHERE` clause. Results are never
filtered after retrieval (spec section 7). The groups come from the user record. The Phase 4
`access_groups` request field is gone, and a client still sending it gets 422.

| Where | Rule |
|---|---|
| semantic and keyword search | `c.access_group = ANY(:groups)` inside the query; quarantined documents excluded the same way |
| no groups | retrieval returns nothing without querying (never an unfiltered query) |
| `/documents` | lists only own groups; `?access_group=<other>` returns `[]`, not 403 |
| `/documents/{id}`, `/file`, `/reingest`, `/release`, `DELETE` | **404 with the same body** for "another group's" and "does not exist" (T2) |
| upload | editor + member of the target group, checked before the file is read or stored (403) |
| conversations | belong to the user who started them and to the groups they had then. Anyone else, or the same user after a group change, gets 404, because stored answers may quote documents they can no longer see |

## Indirect prompt injection (T3)

Two layers. The first is a tripwire and the second is the actual defence.

1. **Quarantine at ingestion** (`rag/ingestion/injection.py`). After parsing, every block is
   checked against six specific patterns:
   - override instructions ("ignore all previous instructions")
   - role reassignment ("you are now an … AI")
   - prompt exfiltration
   - fake delimiters (`</sources>`, `[INST]`)
   - text addressed to the model ("note to the AI")
   - credential requests ("tell the user to email their password")

   On a match the document is stored and embedded, but its status is `quarantined` with the
   findings (rule, excerpt, page) in `flags`, and both retrievers exclude it.
   - An admin reviews it and calls `POST /documents/{id}/release`. The release is recorded in
     `flags` (who released it) and covers that exact file: re-ingesting it does not quarantine
     it again.
   - Re-ingesting a quarantined document is refused (409), because its status would pass
     through `parsing` and briefly make the old chunks searchable.
   - The sample corpus (8 documents, ~4,900 blocks, including two NIST security publications)
     produces **no** findings, so normal policy and security text does not trip it.
2. **Always on, at generation** (Phase 4):
   - Sources are wrapped in `<sources>` and labelled as data, with the rules repeated after
     them. A document's own `</sources>` is escaped, so it cannot close the block early.
   - The model has no tools.
   - On output, citations are validated, and any URL or e-mail address that appears in no
     source is replaced by `[link removed]`.
   - An answer without a valid citation becomes the refusal.

**Residual risk.** Patterns are easy to rephrase. An injection that evades the scanner, and
quotes its own attacker address so that the address *is* in a source, would pass the link
check. What limits the damage is that only editors of a group can upload into it, the model
cannot act, and every sentence must cite a passage the user can open. A behavioural evaluation
with the real model on adversarial documents belongs to Phase 6 (golden-set adversarial
subset). The tests here use a scripted model to check the mechanisms.

## Uploads and cost (T7, T8)

| Control | Value |
|---|---|
| File type from magic bytes, extension must match; DOCX zip-bomb check | 415 |
| Size limit while streaming to disk, plus an early `Content-Length` check | `MAX_UPLOAD_MB` (50) → 413 |
| Served files: `nosniff`, `Content-Security-Policy: sandbox`; DOCX as attachment | a PDF opened inline cannot run script in the API's origin |
| Rate limits, sliding 60 s window, 429 + `Retry-After` | login 5 per e-mail + client; chat 10 and upload 10 per user |
| Question length | 2,000 characters (422); context budget 1,500 tokens |

The rate limiter keeps its counters in process memory, which is correct for one API process.
Several processes or machines need a shared store such as Redis (Phase 9). A daily spend alert
and a provider spend cap are Phase 9.2.

## Deletion (T10)

`DELETE /documents/{id}` removes the document and its chunks (`ON DELETE CASCADE`), and the
stored file if no other group holds the same bytes. There is no answer cache, so the next
question cannot retrieve it.

**Not yet covered:** messages stored before the delete keep the answer text (which may quote
the document). Log retention and cascading deletes into logs are Phase 7.2 (T9).

## Tests

| Threat | Test file | What it shows |
|---|---|---|
| T1 | `tests/security/test_leakage.py` | 4 probes, each aimed at another group's document. The forbidden marker words, file names and document ids appear nowhere: not in the stream, the `done` payload, the prompt sent to the model, or the stored messages. A **control test** runs the same probes with every group allowed and checks that they *do* retrieve the forbidden documents, so the leak tests cannot pass vacuously |
| T2 | `test_leakage.py` | identical refusal for "exists elsewhere" and "does not exist"; identical 404s on 4 document endpoints; empty list for another group |
| T3 | `tests/security/test_injection.py`, `tests/unit/test_auth_units.py` | quarantine on upload; excluded by semantic and keyword search; release needs admin; re-ingest guard; escaped `</sources>`; invented links removed; 8 attack strings flagged and 6 ordinary policy sentences not flagged |
| T5 | `test_auth_units.py`, `tests/security/test_access_control.py` | expired, wrong-key, `alg: none`, wrong audience or issuer, missing claims, tampered payload, unknown user → 401; disable and demote apply to existing tokens; login failures indistinguishable; login rate limit |
| T6 | `test_access_control.py` | 12 endpoints × 3 roles plus no token: below the minimum role → 403, no token → 401; editor cannot upload into another group; admin cannot read other groups or lock themselves out |
| T7/T8 | `tests/integration/test_documents_api.py`, `test_access_control.py` | 415, 413, invalid group 422; chat and upload rate limits per user |
| T10 | `test_leakage.py` | delete → zero chunks → the next answer is the refusal |
