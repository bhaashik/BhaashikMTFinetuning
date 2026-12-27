"""Plan or publish deterministic, document- and text-disjoint MT partitions."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile
import random

from .data import audit, file_hash, normalized, read_jsonl, write_json
from .data_splitting import SPLITS, _ratios, verify_split_integrity
from .review_import import validate_review


def keys(row):
    doc = row.get("document_id", "").strip()
    if not doc:
        raise ValueError("Missing original document ID")
    return {
        ("id", row["id"]),
        ("document", normalized(doc).casefold()),
        *(("text", normalized(row[k]).casefold()) for k in ("source", "target")),
    }


def assign(groups, rows, ratios, seed):
    """Greedy reduction of squared per-route count error, normalized by route size."""

    def route(i):
        return rows[i]["source_lang"], rows[i]["target_lang"]

    total = Counter(route(i) for group in groups for i in group)
    random.Random(seed).shuffle(groups)
    groups.sort(key=len, reverse=True)
    counts = [Counter() for _ in SPLITS]
    result = [[] for _ in SPLITS]
    for n, group in enumerate(groups):
        weight = Counter(map(route, group))

        def gain(j):
            return sum(
                w * (2 * (ratios[j] * total[r] - counts[j][r]) - w) / total[r]
                for r, w in weight.items()
            )

        empty = [j for j, v in enumerate(result) if not v]
        available = empty if len(groups) - n == len(empty) else range(len(SPLITS))
        dest = max(available, key=gain)
        counts[dest].update(weight)
        result[dest].extend(group)
    return result


def partition(rows, blocked, aliases, seed, ratios):
    """Union transitively across documents, both sides, and original review text."""
    rows = sorted(rows, key=lambda r: r["id"])
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated input ID")
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    banned = set()
    for i, r in enumerate(rows):
        if r.get("document_id", "").startswith("unresolved-"):
            raise ValueError("Resolve document provenance before splitting")
        links = keys(r) | aliases.get(r["id"], set())
        if links & blocked:
            banned.add(i)
        for link in links:
            prior = owner.setdefault(link, i)
            parent[root(i)] = root(prior)
    components = defaultdict(list)
    for i in range(len(rows)):
        components[root(i)].append(i)
    reserved = {root(i) for i in banned}
    groups = [g for k, g in components.items() if k not in reserved]
    if len(groups) < 3:
        raise ValueError("Need three independent nonreserved groups")
    ids = assign(groups, rows, _ratios(ratios), seed)
    result = {s: [rows[i] for i in sorted(indices)] for s, indices in zip(SPLITS, ids)}
    excluded = [r["id"] for i, r in enumerate(rows) if root(i) in reserved]
    return result, excluded, len(groups)


def release(
    output,
    *,
    reviews=(),
    plans=(),
    reserve=(),
    seed=42,
    ratios=(0.8, 0.1, 0.1),
    frozen=None,
    base_sources=(),
):
    if bool(reviews) == bool(plans):
        raise ValueError("Choose reviewed exports or a planning run")
    if output.exists():
        raise FileExistsError(output)
    if type(seed) != int or seed < 0:
        raise ValueError("Invalid seed")
    rows = []
    aliases = defaultdict(set)
    blocked = set()
    sources = []
    for path in reserve:
        for row in read_jsonl(path):
            blocked.update(keys(row))
    for path in plans:
        rows.extend(read_jsonl(path))
        sources.append(file_hash(path))
    pins = {}
    originals = {}
    if bool(frozen) != bool(base_sources) or (frozen and not reviews):
        raise ValueError(
            "Supply a frozen plan and all its original sources with reviewed input"
        )
    if frozen:
        spec = json.loads(Path(frozen).read_bytes())
        n = len(spec["reserved"])
        seed, ratios = spec["seed"], spec["ratios"]
        with tempfile.TemporaryDirectory() as tmp:
            if (
                release(
                    Path(tmp) / "check",
                    plans=base_sources,
                    reserve=reserve[:n],
                    seed=seed,
                    ratios=ratios,
                )
                != spec
            ):
                raise ValueError("Frozen plan cannot be reproduced")
        pins = {rid: s for s in SPLITS for rid in spec["assignments"][s]}
        for path in base_sources:
            for r in read_jsonl(path):
                if r["id"] in pins:
                    originals[r["id"]] = r
                else:
                    blocked.update(keys(r))
    placements = {}
    for src, tgt, folder in reviews:
        base = Path(folder)
        validate_review(base, strict_languages=(src, tgt))
        sources.append(file_hash(base / "manifest.json"))
        project = json.loads((base / "review.json").read_bytes())
        original = {
            o.get("id", str(i + 1)): o for i, o in enumerate(project["originals"])
        }
        for row in project["rows"]:
            if row["status"] != "Approved":
                continue
            origins = {
                row["origin"],
                *(s["origin"] for k in ("source", "target") for s in row[k]),
            }
            if frozen:
                if any(
                    oid not in pins or original[oid] != originals[oid]
                    for oid in origins
                ):
                    raise ValueError("Unknown or changed frozen proposal")
                destinations = {pins[oid] for oid in origins}
                if len(destinations) != 1 or row["id"] in placements:
                    raise ValueError("Cross-split origin or duplicate ID")
                placements[row["id"]] = destinations.pop()
            for oid in origins:
                item = original[oid]
                if any(
                    f.startswith("trace-")
                    for f in (item.get("parallel") or {}).get("flags", [])
                ):
                    raise ValueError("Resolve trace warnings first")
                aliases[row["id"]].update(keys(dict(item, id=oid)))
        rows.extend(read_jsonl(base / "approved.jsonl"))
    if frozen:
        parts = {
            s: sorted(
                (r for r in rows if placements[r["id"]] == s), key=lambda r: r["id"]
            )
            for s in SPLITS
        }
        if not all(parts.values()):
            raise ValueError("Frozen split has no reviewed examples")
        excluded, count = [], spec["groups"]
        # Preserve all original identities even if a linked row was rejected.
        locked = {link: pins[oid] for oid, r in originals.items() for link in keys(r)}
        for s, part in parts.items():
            for r in part:
                if any(locked.get(link, s) != s for link in keys(r) | aliases[r["id"]]):
                    raise ValueError("Reviewed text overlaps another frozen partition")
    else:
        parts, excluded, count = partition(rows, blocked, aliases, seed, ratios)
    set_excluded = set(excluded)
    included = [r for r in rows if r["id"] not in set_excluded]
    manifest = dict(
        format="bhaashik.release/1",
        mode="plan" if plans else "reviewed",
        seed=seed,
        ratios=list(ratios),
        sources=sources,
        reserved=[file_hash(p) for p in reserve],
        excluded_ids=excluded,
        input_count=len(rows),
        groups=count,
        routes={
            s: dict(Counter(r["source_lang"] + "-" + r["target_lang"] for r in part))
            for s, part in parts.items()
        },
    )
    if frozen:
        manifest["frozen_sha256"] = file_hash(frozen)
        manifest["groups_in_frozen_plan"] = manifest.pop("groups")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        paths = {}
        seen = set()
        for split, part in parts.items():
            links = set()
            for r in part:
                links.update(keys(r) | aliases.get(r["id"], set()))
            if links & (seen | blocked):
                raise ValueError("Cross-split or reserved leakage")
            seen.update(links)
            path = paths[split] = stage / (split + ".jsonl")
            path.write_bytes(
                b"".join(
                    json.dumps(
                        r, sort_keys=True, ensure_ascii=False, allow_nan=False
                    ).encode()
                    + b"\n"
                    for r in part
                )
            )
        manifest["audit"] = audit(paths, reject_within_split_duplicates=bool(reviews))
        manifest["integrity"] = verify_split_integrity(included, paths)
        if plans:
            for p in paths.values():
                p.unlink()
            manifest["assignments"] = {
                k: [r["id"] for r in v] for k, v in parts.items()
            }
        write_json(stage / "manifest.json", manifest)
        stage.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--review",
        action="append",
        nargs=3,
        metavar=("SOURCE", "TARGET", "FOLDER"),
        default=[],
    )
    group.add_argument("--plan", action="append", type=Path, default=[])
    parser.add_argument("--reserve", type=Path, action="append", default=[])
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--base-source", type=Path, action="append", default=[])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.8, 0.1, 0.1))
    args = parser.parse_args()
    result = release(
        args.output,
        reviews=args.review,
        frozen=args.frozen,
        base_sources=args.base_source,
        plans=args.plan,
        reserve=args.reserve,
        seed=args.seed,
        ratios=args.ratios,
    )
    print(json.dumps(result["audit"]["counts"]))


if __name__ == "__main__":
    main()
