"""Versioned prompt templates (Phase 4.2).

A prompt is a file in prompts/, named <purpose>_v<N>.md, with a "=== system ===" and a
"=== user ===" section (an HTML comment at the top documents it and is not sent, nor hashed:
editing the comment does not make a new version). Released
versions are never edited: a change is a new file, and every answer records the prompt name
and the hash of its text, so an answer can always be traced to the exact prompt that made it.

Placeholders like {question} are filled in ONE pass: a value that itself contains "{context}"
(a document can say anything) is inserted literally, never expanded again.
"""

import hashlib
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from rag.generation.llm_client import Message

PROMPTS_DIR = Path(__file__).parent / "prompts"
REFUSAL = "I couldn't find this in the documents you have access to."

_SECTION = re.compile(r"^=== (system|user) ===\s*$", re.MULTILINE)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")


@dataclass(frozen=True)
class Prompt:
    name: str
    system: str
    user: str
    sha: str  # first 12 hex chars of sha256 of the text sent (comments excluded)

    @property
    def placeholders(self) -> set[str]:
        return set(_PLACEHOLDER.findall(self.system + self.user))

    def render(self, **values: str) -> list[Message]:
        missing = self.placeholders - values.keys()
        if missing:
            raise KeyError(f"prompt {self.name} needs values for {sorted(missing)}")

        def fill(template: str) -> str:
            return _PLACEHOLDER.sub(lambda m: values.get(m[1], m[0]), template)

        return [
            {"role": "system", "content": fill(self.system)},
            {"role": "user", "content": fill(self.user)},
        ]


@cache
def load_prompt(name: str) -> Prompt:
    if not re.fullmatch(r"[a-z]+_v\d+", name):
        raise ValueError(f"invalid prompt name {name!r} (expected e.g. answer_v1)")
    path = PROMPTS_DIR / f"{name}.md"
    raw = path.read_bytes()
    text = _COMMENT.sub("", raw.decode("utf-8"))
    parts = _SECTION.split(text)
    # split -> ["", "system", "<text>", "user", "<text>"]
    sections = dict(zip(parts[1::2], (p.strip() for p in parts[2::2]), strict=True))
    if set(sections) != {"system", "user"}:
        raise ValueError(f"{path.name} must have one system and one user section")
    sent = f"{sections['system']}\n\0\n{sections['user']}".encode()
    return Prompt(name, sections["system"], sections["user"], hashlib.sha256(sent).hexdigest()[:12])


_SOURCES_TAG = re.compile(r"<\s*/?\s*sources\s*>", re.IGNORECASE)


def neutralize_sources_tags(text: str) -> str:
    """A document cannot close the <sources> block early and pose as the user (T3)."""
    return _SOURCES_TAG.sub(lambda m: m[0].replace("<", "&lt;").replace(">", "&gt;"), text)
