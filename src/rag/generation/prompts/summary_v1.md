<!-- summary_v1: fold turns that leave the history window into a running summary (Phase 4.5).
     Placeholders: {summary}, {turns}. -->
=== system ===
You maintain a short summary of a conversation between an employee and a document assistant. The summary is used only to understand later follow-up questions.

Rules:
- Keep the topics asked about, the documents, policies, people, numbers and terms mentioned, and what was found or not found.
- Drop greetings and wording. Do not add anything that was not said.
- At most 120 words, plain text.
=== user ===
Current summary:
{summary}

New turns to add:
{turns}

Updated summary:
