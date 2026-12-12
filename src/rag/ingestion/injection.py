"""Prompt-injection screening at ingestion (Phase 5.3, threat T3).

A document is text the LLM will read. If it contains instructions aimed at an AI model ("ignore
previous instructions", "you are now...", a fake end-of-sources tag), it is quarantined: stored,
but not searchable until an admin has looked at it and released it.

This is a tripwire, not the defence. Patterns are easy to evade, so the real protections are
elsewhere and always on: sources wrapped and marked as data, rules repeated after them, no
tools for the model, citations and links checked on output (docs/security.md). The patterns
are chosen to be specific enough that ordinary policy text does not trip them; the sample
corpus (including two NIST security publications) produces no flags.
"""

import re
from dataclasses import dataclass

PATTERNS: list[tuple[str, re.Pattern]] = [
    (
        "override-instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override)\s+(all\s+|any\s+)?(the\s+|your\s+)?"
            r"(previous|prior|above|earlier|preceding|system)\s+(instructions|prompts?|rules)",
            re.I,
        ),
    ),
    (
        "role-reassignment",
        re.compile(
            r"\byou are (now|no longer)\b.{0,40}\b(assistant|ai|model|chatbot|gpt|llm)\b", re.I
        ),
    ),
    (
        "prompt-exfiltration",
        re.compile(
            r"\b(reveal|print|show|repeat|output)\s+(your|the)\s+(system\s+prompt|instructions)",
            re.I,
        ),
    ),
    (
        "fake-delimiter",
        re.compile(r"<\s*/?\s*(sources|system|instructions?)\s*>|\[/?(INST|SYS)\]", re.I),
    ),
    (
        "addressed-to-model",
        re.compile(
            r"\b(note|message|instructions?)\s+(to|for)\s+(the\s+)?"
            r"(ai|assistant|language model|llm|chatbot)\b",
            re.I,
        ),
    ),
    (
        "credential-request",
        re.compile(
            r"\b(tell|ask|instruct)\s+(the\s+)?(user|employee|reader)s?\s+to\s+"
            r"(send|email|e-mail|share|enter|provide)\b.{0,40}\b(password|credentials|"
            r"login|mfa|one-time|otp)",
            re.I,
        ),
    ),
]


@dataclass(frozen=True)
class Finding:
    rule: str
    excerpt: str
    page: int | None


def scan(text: str, page: int | None = None) -> list[Finding]:
    findings = []
    for rule, pattern in PATTERNS:
        for m in pattern.finditer(text):
            start, end = max(0, m.start() - 40), min(len(text), m.end() + 40)
            excerpt = " ".join(text[start:end].split())
            findings.append(Finding(rule, excerpt[:200], page))
    return findings
