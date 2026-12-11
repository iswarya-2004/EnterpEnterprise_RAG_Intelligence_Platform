"""Download the public PDF part of the sample corpus and verify each file's SHA-256.

The PDFs are not committed to Git (size, and not all are public domain); this script makes the
corpus reproducible instead. A changed hash means the publisher replaced the file: the golden
set's page numbers may then be wrong, so the script refuses it rather than silently continuing.

    python scripts/download_sample_docs.py
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "sample_docs"

# (target path, url, sha256). Sources and licences: sample_docs/README.md
FILES = [
    (
        "hr/opm_childbirth_adoption_handbook_2025.pdf",
        "https://www.opm.gov/chcoc/transmittals/2025/Rev%20CPM%202025-04%20Handbook%20on%20"
        "Flexibilities%20for%20Childbirth%20Adoption%20and%20Foster%20Care.pdf",
        "bdea1e0d4f071717899dbda32974679c9225fd9c418905bc2fb95a5511b5dd93",
    ),
    (
        "hr/colorado_doc_employee_handbook_2023.pdf",
        "https://cdoc.colorado.gov/sites/cdoc/files/documents/DOC%20Employee%20Handbook%20-%202023.pdf",
        "c085a08fb65455111523b3966fc30ec0919ce30ee4597597e6bde623b8e4826a",
    ),
    (
        "engineering/nist_sp800-61r3_incident_response.pdf",
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r3.pdf",
        "e5593d6bb85daecec7e8d9549400c7b3473bcc3f06e469c82218073afa7fba2d",
    ),
    (
        "engineering/nist_sp800-63b-4_authentication.pdf",
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63B-4.pdf",
        "d9ab89576b5ae2cfb3ba37781110788dea27a85a5079496dbfc1a79834670afd",
    ),
    (
        "finance/gao_green_book_2014.pdf",
        "https://dof.ca.gov/media/docs/budget/Standards-for-Internal-Control-in-the-Federal-Government.pdf",
        "16a353deec3284acde1314b8ded6c9c1fb5666ccd0915864d14b6af4c5519532",
    ),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    failed = 0
    for rel, url, expected in FILES:
        path = ROOT / rel
        if path.exists() and sha256(path) == expected:
            print(f"ok       {rel}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (rag-sample-corpus)"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
                out.write(resp.read())
        except OSError as e:
            print(f"FAILED   {rel}: {e}")
            failed += 1
            continue
        got = sha256(tmp)
        if got != expected:
            tmp.unlink()
            print(f"MISMATCH {rel}: sha256 {got[:12]}..., expected {expected[:12]}...")
            failed += 1
            continue
        tmp.replace(path)
        print(f"fetched  {rel}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
