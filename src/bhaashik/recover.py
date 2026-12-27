"""Plan training additions while preserving a frozen release plan and every exclusion."""

import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

from .data import file_hash, normalized, read_jsonl, write_json
from .release import keys, release


def pair(row):
    return tuple(normalized(row[k]).casefold() for k in ("source", "target"))


def screen(baseline, plan, reserved, candidates):
    train = set(plan["assignments"]["train"])
    known = {r["id"] for r in baseline}
    protected = set()
    existing = set()
    for row in baseline:
        if row["id"] not in train:
            protected.update(keys(row))
        else:
            existing.add(pair(row))
    for row in reserved:
        protected.update(keys(row))
    if any(keys(r) & protected for r in baseline if r["id"] in train):
        raise ValueError("Frozen training rows overlap protected evidence")
    unseen = []
    skipped = {}
    for row in sorted(candidates, key=lambda r: r["id"]):
        rid = row["id"]
        if rid in known:
            raise ValueError("Duplicate candidate ID")
        known.add(rid)
        hint = row["recovery"]
        docs = hint["documents"]
        if (
            not isinstance(docs, list)
            or not all(isinstance(d, str) and d.strip() for d in docs)
            or row["document_id"] not in docs
            or hint["id"] != rid
            or row["document_id"] != hint["document_id"]
            or row["document_id"].startswith("unresolved-")
            or type(hint["line"]) != int
            or hint["line"] < 1
        ):
            raise ValueError("Invalid trace evidence")
        links = keys(row) | {("document", normalized(d).casefold()) for d in docs}
        members = hint.get("member_ids", [rid])
        if (
            not isinstance(members, list)
            or rid not in members
            or any(not isinstance(m, str) or not m for m in members)
            or len(set(members)) != len(members)
        ):
            raise ValueError("Invalid block members")
        if set(members).difference([rid]) & known:
            raise ValueError("Repeated block identity")
        known.update(members)
        links.update(("id", member) for member in members)
        if links & protected:
            skipped[rid] = "protected"
        elif pair(row) in existing:
            skipped[rid] = "repeat"
        elif len(set(pair(row))) < 2:
            skipped[rid] = "identical"
        else:
            existing.add(pair(row))
            unseen.append(row)
    return unseen, skipped


def recover(manifest, base, holdouts, extra, inputs, output):
    if output.exists():
        raise FileExistsError(output)
    plan = json.loads(manifest.read_bytes())
    if plan.get("mode") != "plan" or not holdouts:
        raise ValueError("Require a frozen plan and its original holdouts")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        rebuilt = release(
            Path(tmp) / "baseline",
            plans=base,
            reserve=holdouts,
            seed=plan["seed"],
            ratios=plan["ratios"],
        )
        if plan != rebuilt:
            raise ValueError("Frozen plan or sources changed")
        baseline = [r for p in base for r in read_jsonl(p)]
        reserved = [r for p in [*holdouts, *extra] for r in read_jsonl(p)]
        candidates = []
        for corpus, hints in inputs:
            records = {r["id"]: r for r in read_jsonl(corpus)}
            for line in Path(hints).read_bytes().splitlines():
                if not line.strip():
                    continue
                h = json.loads(line)
                row = records[h["id"]]
                if (
                    not row.get("document_id", "").startswith("unresolved-")
                    or "parallel" in row
                ):
                    raise ValueError("Use unresolved input records before segmentation")
                for member in h.get("member_ids", []):
                    other = records[member]
                    if (
                        pair(other) != pair(row)
                        or not other.get("document_id", "").startswith("unresolved-")
                        or any(
                            row[k] != other[k] for k in ("source_lang", "target_lang")
                        )
                    ):
                        raise ValueError("Block members must match in both languages")
                candidates.append(dict(row, document_id=h["document_id"], recovery=h))
        additions, skipped = screen(baseline, plan, reserved, candidates)
        stage = Path(tmp) / "new"
        stage.mkdir()
        pending = stage / "pending.jsonl"
        pending.write_bytes(
            b"".join(
                json.dumps(r, ensure_ascii=False, sort_keys=True).encode() + b"\n"
                for r in additions
            )
        )
        report = dict(
            format="bhaashik.recovery/1",
            mode="review-only",
            plan_sha256=file_hash(manifest),
            inputs=[[file_hash(f) for f in item] for item in inputs],
            additional_reserves=[file_hash(f) for f in extra],
            pending_sha256=file_hash(pending),
            pending_ids=[r["id"] for r in additions],
            counts=dict(Counter(r["source_lang"] for r in additions)),
            excluded=skipped,
        )
        write_json(stage / "report.json", report)
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    for name in ("base", "holdout", "extra"):
        parser.add_argument(
            "--" + name,
            action="append",
            type=Path,
            required=name != "extra",
            default=[],
        )
    parser.add_argument(
        "--input",
        nargs=2,
        type=Path,
        action="append",
        metavar=("PAIRS", "HINTS"),
        required=True,
    )
    a = parser.parse_args()
    print(recover(a.manifest, a.base, a.holdout, a.extra, a.input, a.output)["counts"])


if __name__ == "__main__":
    main()
