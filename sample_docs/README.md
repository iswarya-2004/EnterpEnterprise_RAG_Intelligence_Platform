# Sample corpus

Documents for development and evaluation, grouped by **access group** (the folder name).
Files are not committed; rebuild them with:

```bash
python scripts/download_sample_docs.py   # public PDFs, SHA-256 verified
python scripts/make_sample_docx.py       # synthetic Acme DOCX files
```

| Group | File | Source | Licence | Why it is useful |
|---|---|---|---|---|
| hr | `opm_childbirth_adoption_handbook_2025.pdf` (146 p.) | US Office of Personnel Management, CPM 2025-04 | US federal work, public domain | Long policy with deep headings, tables, worked scenarios |
| hr | `colorado_doc_employee_handbook_2023.pdf` (39 p.) | Colorado Dept. of Corrections | Public state document (not committed) | **No bookmarks**: tests heading detection from fonts |
| hr | `acme_parental_leave_policy_2026.docx` | Generated, fictional | Ours | Known answers; contractors vs employees; entitlement table |
| engineering | `nist_sp800-61r3_incident_response.pdf` (48 p.) | NIST | US federal work, public domain | Table-heavy (28 of 48 pages) |
| engineering | `nist_sp800-63b-4_authentication.pdf` (129 p.) | NIST | US federal work, public domain | Headings embedded in body blocks; normative SHALL/SHOULD text |
| engineering | `acme_payments_runbook.docx` | Generated, fictional | Ours | Exact error codes (`PAY-E4012`) for keyword-search tests |
| finance | `gao_green_book_2014.pdf` (86 p.) | US GAO, GAO-14-704G (copy hosted by CA Dept. of Finance) | US federal work, public domain | **Superseded** by the 2025 edition: an "outdated document" case for Phase 9 |
| finance | `acme_travel_expense_policy_2026.docx` | Generated, fictional | Ours | Numbers in tables, approval thresholds |

Access-control tests (Phase 5) rely on the groups: an `engineering` user must never retrieve
anything from `hr/` or `finance/`.
