"""Optional integrity check for one authorized local R1 download. Never extracts files."""

import argparse
import hashlib
import re
import zipfile
from pathlib import Path

p = argparse.ArgumentParser(
    description=__doc__,
    epilog="Example: python verify_zip.py paired review.zip SHA256_FROM_STEP_10",
)
p.add_argument("role", choices=["trial", "paired", "single", "publication"])
p.add_argument("archive", type=Path)
p.add_argument("sha256", help="Trusted 64-hex digest printed by the original notebook")
a = p.parse_args()
if not re.fullmatch("[a-fA-F0-9]{64}", a.sha256):
    p.error("Copy the full trusted SHA-256.")
with a.archive.open("rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != a.sha256.lower():
        p.error("Checksum mismatch. Obtain an intact download.")
with zipfile.ZipFile(a.archive) as z:
    if not z.namelist() or z.testzip() is not None:
        p.error("Empty or corrupt archive.")
    required = {
        "trial": set(),
        "publication": {"summary.md", "summary.tex", "scores.png", "signals.png"},
        "paired": {"analysis.json", "index.html", "revisions.json", "paired.json"},
        "single": {"analysis.json", "index.html", "revisions.json"},
    }[a.role]
    if required - {Path(n).name for n in z.namelist()}:
        p.error("Missing expected report files. Check archive type and stage.")
print(
    "Digest and ZIP integrity passed. Confirm model revisions, route counts and provenance manually."
)
