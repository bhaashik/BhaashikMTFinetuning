"""Verify a PyAlign review export before passing sentences to MT experiments."""

import argparse
import json
from pathlib import Path
import shutil

from .data import audit, file_hash, read_jsonl, normalized

FIELDS = (
    "document_id",
    "source_lang",
    "target_lang",
    "domain",
    "license",
    "provenance",
)
STATES = ("Approved", "Rejected", "Flagged", "Pending")


def duplicate_documents(rows):
    """Return IDs of identical ordered bilingual documents without removing any."""
    docs = {}
    for row in rows:
        if row.get("document_id"):
            pair = tuple(
                (row.get(k + "_lang"), normalized(row[k])) for k in ("source", "target")
            )
            docs.setdefault(row["document_id"], []).append(pair)
    groups = {}
    for doc, pairs in docs.items():
        groups.setdefault(tuple(pairs), []).append(doc)
    return [ids for ids in groups.values() if len(ids) > 1]


def validate_review(folder):
    """Verify local file integrity, accounting and agreement with human decisions."""
    root = Path(folder)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    if manifest.get("format") != "bhaashik.review-export/1":
        raise ValueError("Unknown review export format")
    files = {
        "review.json",
        "counts.json",
        "approved.jsonl",
        "sentence-reviewed.jsonl",
        "sentence-proposals.jsonl",
        "revisions.jsonl",
        "rejected.jsonl",
        "flagged.jsonl",
        "pending.jsonl",
        "unmatched.jsonl",
    }
    if set(manifest["sha256"]) != files:
        raise ValueError("Unexpected review export contents")
    for name in sorted(files):
        if file_hash(root / name) != manifest["sha256"][name]:
            raise ValueError(f"Review checksum mismatch for {name}")
    project = json.loads((root / "review.json").read_text(encoding="utf8"))
    if project["format"] != "bhaashik.review/2":
        raise ValueError("Resave project using PyAlign review version 2")
    rows = project["rows"]
    original = {o.get("id", str(i + 1)): o for i, o in enumerate(project["originals"])}
    if len(original) != len(project["originals"]) or len(
        {r["id"] for r in rows}
    ) != len(rows):
        raise ValueError("Duplicate identity in review")
    expected = []
    groups = {state.lower(): [] for state in STATES}
    groups["unmatched"] = []
    for row in rows:
        statuses = [row["decisions"][k] for k in ("translation", "sentence")]
        if not all(s in STATES for s in statuses):
            raise ValueError("Unknown MT review decision")
        # Rejection takes priority over flags, followed by pending decisions.
        status = next(
            s for s in ("Rejected", "Flagged", "Pending", "Approved") if s in statuses
        )
        if row["status"] != status:
            raise ValueError("Inconsistent MT review decision")
        if any(
            not any(s["text"].strip() for s in row[k]) for k in ("source", "target")
        ):
            groups["unmatched"].append(row)
        groups[status.lower()].append(row)
        if status != "Approved":
            continue
        origin = original[row["origin"]]
        record = {
            "id": row["id"],
            **{k: origin[k] for k in FIELDS if origin.get(k) is not None},
        }
        for side in ("source", "target"):
            if not row[side] or any(not s["text"].strip() for s in row[side]):
                raise ValueError("Empty approved segment")
            for seg in row[side]:
                if any(original[seg["origin"]].get(k) != origin.get(k) for k in FIELDS):
                    raise ValueError("Cross-document or language mismatch")
            record[side] = " ".join(s["text"].strip() for s in row[side])
        expected.append(record)
    counts = dict(
        rows=len(rows),
        originals=len(original),
        **{k: len(v) for k, v in groups.items()},
    )
    if counts != manifest["counts"] or counts != json.loads(
        (root / "counts.json").read_text()
    ):
        raise ValueError("Review counts disagree")
    del groups["approved"]
    for name, items in dict(
        groups,
        **{
            "sentence-reviewed": rows,
            "sentence-proposals": project["originals"],
            "revisions": project["history"],
        },
    ).items():
        with (root / (name + ".jsonl")).open(encoding="utf8") as stream:
            if [json.loads(line) for line in stream] != items:
                raise ValueError(f"Inconsistent {name} rows")
    approved = root / "approved.jsonl"
    if not expected:
        raise ValueError("No approved training pairs")
    if read_jsonl(approved) != expected:
        raise ValueError("MT export disagrees with reviewed sentence pairs")
    flagged = {}
    for r in rows:
        if r["status"] != "Approved":
            continue
        origins = {
            r["origin"],
            *(s["origin"] for k in ("source", "target") for s in r[k]),
        }
        reasons = set()
        for key in origins:
            info = original[key].get("parallel")
            if isinstance(info, dict) and info.get("format") == "bhaashik.parallel/1":
                reasons.update(
                    f
                    for f in info["flags"]
                    if f.startswith("direction-") or f in {"gap", "duplicate-document"}
                )
        if reasons:
            flagged[r["id"]] = sorted(reasons)
    return {
        "review_counts": counts,
        "audit": audit({"approved": approved}),
        "duplicate_documents": duplicate_documents(expected),
        "approved_proposal_warnings": flagged,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, help="Copy approved JSONL to a new path")
    args = parser.parse_args()
    report = validate_review(args.folder)
    if args.output:
        with (
            (args.folder / "approved.jsonl").open("rb") as src,
            args.output.open("xb") as dst,
        ):
            shutil.copyfileobj(src, dst)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
