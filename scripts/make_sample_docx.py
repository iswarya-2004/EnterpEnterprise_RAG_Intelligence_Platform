"""Generate the synthetic DOCX part of the sample corpus (fictional company "Acme Corp").

Why synthetic: public DOCX policies are rare, and we need documents whose every fact we know,
so golden-set questions (Phase 2) have certain answers, including tricky ones (contractors vs
employees, an exact error code, a number inside a table).

    python scripts/make_sample_docx.py            # writes into sample_docs/<group>/
"""

from pathlib import Path

import docx
from docx.enum.text import WD_BREAK

ROOT = Path(__file__).resolve().parents[1] / "sample_docs"
NOTICE = "Fictional sample document for the RAG platform test corpus. Acme Corp is not real."


def _table(doc, rows: list[list[str]]) -> None:
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            table.cell(r, c).text = value


def _page_break(doc) -> None:
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def _bullets(doc, items: list[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def parental_leave_policy() -> docx.Document:
    doc = docx.Document()
    doc.core_properties.title = "Acme Parental Leave Policy 2026"
    doc.add_paragraph("Acme Parental Leave Policy 2026", style="Title")
    doc.add_paragraph(NOTICE)
    doc.add_paragraph("Policy ID: HR-POL-014. Version 3.0. Effective date: 1 January 2026.")

    doc.add_heading("1. Purpose", level=1)
    doc.add_paragraph(
        "This policy sets out paid leave for employees who become parents through birth, "
        "adoption or foster placement. It replaces the 2024 Family Leave Policy (HR-POL-009)."
    )
    doc.add_heading("2. Eligibility", level=1)
    doc.add_heading("2.1 Employees", level=2)
    doc.add_paragraph(
        "Permanent employees, full-time or part-time, are eligible after completing six months "
        "of continuous service on the date the child arrives. Part-time employees receive leave "
        "pro rata to their contracted hours."
    )
    doc.add_heading("2.2 Contractors and agency workers", level=2)
    doc.add_paragraph(
        "Contractors, consultants and agency workers are not eligible for paid parental leave "
        "under this policy. Their entitlements are set by their own contract or agency. They may "
        "take up to 4 weeks of unpaid leave with the agreement of their engagement manager."
    )

    _page_break(doc)
    doc.add_heading("3. Leave entitlements", level=1)
    doc.add_paragraph("Eligible employees receive the following paid leave at full base salary:")
    _table(
        doc,
        [
            ["Situation", "Paid leave", "Must start within"],
            ["Birth parent", "16 weeks", "12 months of birth"],
            ["Non-birth parent", "10 weeks", "12 months of birth"],
            ["Adoption (each adoptive parent)", "12 weeks", "12 months of placement"],
            ["Long-term foster placement", "6 weeks", "6 months of placement"],
        ],
    )
    doc.add_paragraph(
        "Leave may be taken in up to three blocks of at least two weeks each. Multiple births "
        "or adoptions at the same time do not increase the entitlement."
    )
    doc.add_heading("4. Requesting leave", level=1)
    _bullets(
        doc,
        [
            "Submit form HR-17 in the HR portal at least 30 days before leave starts.",
            "Attach a medical certificate (birth) or placement letter (adoption, foster).",
            "Your manager must approve the dates within 5 working days.",
        ],
    )

    _page_break(doc)
    doc.add_heading("5. Returning to work", level=1)
    doc.add_paragraph(
        "Employees may use a phased return: for up to 4 weeks after leave ends they may work 60% "
        "of their contracted hours on full pay. Requests for flexible working after return are "
        "handled under the Flexible Working Policy (HR-POL-021)."
    )
    doc.add_heading("6. Policy owner", level=1)
    doc.add_paragraph(
        "This policy is owned by People Operations. Questions: hr-policies@acme.example. "
        "The policy is reviewed every 12 months."
    )
    return doc


def payments_runbook() -> docx.Document:
    doc = docx.Document()
    doc.core_properties.title = "Payments Service Runbook"
    doc.add_paragraph("Payments Service Runbook", style="Title")
    doc.add_paragraph(NOTICE)

    doc.add_heading("1. Service overview", level=1)
    doc.add_paragraph(
        "The payments service (payments-api) authorises card payments and writes ledger entries. "
        "It runs 6 replicas behind the internal load balancer and uses the ledger PostgreSQL "
        "cluster. Owning team: Payments Platform. On-call rotation: payments-oncall."
    )
    doc.add_heading("2. Alerts and error codes", level=1)
    _table(
        doc,
        [
            ["Code", "Meaning", "First action"],
            [
                "PAY-E4012",
                "Settlement queue backlog above 10,000 messages",
                "Scale settlement-worker to 12 replicas",
            ],
            [
                "PAY-E4019",
                "Card network timeout rate above 5% for 5 minutes",
                "Fail over to the secondary card network",
            ],
            [
                "PAY-E5003",
                "Ledger database connection pool exhausted",
                "Restart payments-api pods one at a time",
            ],
            [
                "PAY-W2001",
                "Fraud score service latency above 300 ms",
                "Enable fraud-score cache fallback",
            ],
        ],
    )

    _page_break(doc)
    doc.add_heading("3. Procedures", level=1)
    doc.add_heading("3.1 Rolling restart", level=2)
    doc.add_paragraph(
        "Restart pods one at a time with: kubectl rollout restart deployment/payments-api -n "
        "payments. Wait until each new pod is Ready before the next restarts. Never restart all "
        "replicas at once: in-flight authorisations would be lost."
    )
    doc.add_heading("3.2 Rollback", level=2)
    doc.add_paragraph(
        "Roll back with: kubectl rollout undo deployment/payments-api -n payments. A rollback "
        "needs approval from the incident commander for SEV1 and SEV2 incidents."
    )
    doc.add_heading("4. Escalation", level=1)
    _table(
        doc,
        [
            ["Severity", "Definition", "Response"],
            [
                "SEV1",
                "Payments failing for more than 5% of customers",
                "Page on-call within 5 minutes; incident commander assigned",
            ],
            [
                "SEV2",
                "Degraded latency or a single card network down",
                "Page on-call within 15 minutes",
            ],
            ["SEV3", "No customer impact", "Ticket, next business day"],
        ],
    )
    doc.add_paragraph("Post-incident reviews are due within 5 business days of any SEV1 or SEV2.")
    return doc


def travel_expense_policy() -> docx.Document:
    doc = docx.Document()
    doc.core_properties.title = "Acme Travel and Expense Policy 2026"
    doc.add_paragraph("Acme Travel and Expense Policy 2026", style="Title")
    doc.add_paragraph(NOTICE)
    doc.add_paragraph("Policy ID: FIN-POL-003. Effective date: 1 February 2026. Owner: Finance.")

    doc.add_heading("1. Booking travel", level=1)
    doc.add_paragraph(
        "Book flights and hotels through the corporate travel portal. Economy class is required "
        "for flights under 6 hours; premium economy is allowed for flights of 6 hours or more. "
        "Business class requires CFO approval."
    )
    doc.add_heading("2. Daily allowances", level=1)
    _table(
        doc,
        [
            ["City tier", "Examples", "Meals per day", "Hotel cap per night"],
            ["Tier 1", "New York, London, Tokyo", "$90", "$350"],
            ["Tier 2", "Chicago, Berlin, Singapore", "$70", "$250"],
            ["Tier 3", "All other cities", "$55", "$180"],
        ],
    )
    doc.add_paragraph(
        "Alcohol is not reimbursable, except at approved client entertainment events."
    )

    _page_break(doc)
    doc.add_heading("3. Approvals", level=1)
    _bullets(
        doc,
        [
            "Trips under $2,000 total: line manager approval.",
            "Trips from $2,000 to $5,000: department head approval.",
            "Trips over $5,000 or any international trip: VP approval before booking.",
        ],
    )
    doc.add_heading("4. Claiming expenses", level=1)
    doc.add_paragraph(
        "Submit claims in the expense system within 30 days of returning. Itemised receipts are "
        "required for every expense over $25. Claims submitted after 90 days are rejected. "
        "Personal car use is reimbursed at $0.62 per mile."
    )
    doc.add_heading("5. Corporate cards", level=1)
    doc.add_paragraph(
        "Corporate cards must not be used for personal purchases. Personal charges made by "
        "mistake must be repaid within 10 days and reported to finance-cards@acme.example."
    )
    return doc


def main() -> None:
    outputs = {
        "hr/acme_parental_leave_policy_2026.docx": parental_leave_policy,
        "engineering/acme_payments_runbook.docx": payments_runbook,
        "finance/acme_travel_expense_policy_2026.docx": travel_expense_policy,
    }
    for rel, build in outputs.items():
        path = ROOT / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        build().save(path)
        print("wrote", path.relative_to(ROOT.parent))


if __name__ == "__main__":
    main()
