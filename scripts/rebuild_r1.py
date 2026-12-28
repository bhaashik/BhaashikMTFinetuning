"""Replay the frozen R1 development selection from six private UTF-8 files.

The only accepted result is the public R1 digest. All output stays in a
new private directory outside the three checkouts. No training set is made.
"""

import argparse
import hashlib
import json
import random
import runpy
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED = "929ebc826f2251b22e38ace87270f3e1435349d8a799da01264050b8c6cc7441"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def norm(value):
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def lines(path):
    text = path.read_text(encoding="utf-8-sig")
    if text.startswith("version https://git-lfs"):
        raise ValueError(f"Run git lfs pull in EmbedAlign before tracing {path.name}")
    return text.splitlines()


def file_for(folder, lang):
    paths = list(folder.glob("*." + lang + ".txt"))
    if len(paths) != 1 or not paths[0].name.startswith("corpus-part-"):
        raise ValueError(
            f"Expected one original corpus-part-* file for {lang} in {folder}"
        )
    return paths[0]


def require(condition):
    if not condition:
        raise ValueError(
            "Source identity, isolation or size check failed. Check the original files and repository revisions."
        )


def files(d):
    paths = sorted(d.glob("*.txt"))
    m = {(p.name.split("_")[0], ".wx." in p.name): p for p in paths}
    require(len(m) == len(paths))
    return m


def trace_inputs(base, corpus, private):
    trace = runpy.run_path(
        str(base / "src/bilingual_embeddings/corpus_repair/trace.py")
    )
    key = trace["key"]
    inputs = []
    for lang, a, b in [
        ("bho", "Bhojpuri_Files", "Hindi_Files"),
        ("mai", "maithili", "hindi"),
        ("mag", "Maghai", "Hindi"),
    ]:
        root = base / "input/PV-BMM-Plain-Text/plain-text" / (lang + "-hin")
        if lang == "bho":
            root = root / "Hi-Bh_Parallel-Corpus_PART-1"
        s, t = files(root / a), files(root / b)
        require(s.keys() == t.keys())
        idx = trace["DocumentIndex"](
            {
                "document_id": p.relative_to(base).as_posix(),
                "source": lines(p),
                "target": lines(t[k]),
            }
            for k, p in s.items()
        )
        folder = corpus / (lang + "-hin")
        src, tgt = [lines(file_for(folder, language)) for language in (lang, "hin")]
        pairs = list(zip(map(key, src), map(key, tgt), strict=True))
        counts = Counter()
        inputs.extend(file_for(folder, code) for code in (lang, "hin"))
        path = private / (lang + "-trace.jsonl")
        inputs.append(path)
        with path.open("x", encoding="utf8", newline="\n") as out:
            for n, (x, y) in enumerate(pairs, 1):
                r = idx.locate({"id": f"{lang}:{n}", "source": x, "target": y})
                counts[r["status"]] += 1
                print(json.dumps(r, sort_keys=True), file=out)
        print(
            lang,
            len(pairs),
            len(pairs) - len(set(pairs)),
            sum(x == y for x, y in pairs),
            sum(max(len(x), len(y)) > 3 * min(len(x), len(y)) for x, y in pairs),
            sum(not x or not y for x, y in pairs),
            dict(counts),
        )
    return {
        (
            "private/" + p.relative_to(private).as_posix()
            if p.parent == private
            else "private/bmm-human-sen-aligned-corpus/"
            + p.relative_to(corpus).as_posix()
        ): sha(p.read_bytes())
        for p in inputs
    }


def select(corpus, out, inputs):
    from bhaashik.align.dev_bundle import encode, export
    from bhaashik.align.parallel import diagnostics

    rows = []
    blocked = set()
    bench = set()
    banned = set()
    for language in ["bho", "mai", "mag"]:
        root = corpus / (language + "-hin")
        a, b = [
            file_for(root, k).read_text(encoding="utf-8-sig").splitlines()
            for k in (language, "hin")
        ]
        windows = random.Random(42).sample(range(len(a) // 10), 100)
        for i, (x, y, t) in enumerate(
            zip(
                a,
                b,
                map(json.loads, lines(out / (language + "-trace.jsonl"))),
                strict=True,
            )
        ):
            require(t["id"] == f"{language}:{i + 1}")
            key = (norm(x), norm(y))
            if i // 10 in windows:
                bench.add(t["id"])
                blocked.update(key)
                banned.update(c["document_id"] for c in t["candidates"])
            if t["status"] != "same-line":
                continue
            d = t["candidates"][0]["document_id"]
            rows.append(
                (
                    language,
                    d,
                    key,
                    {
                        "id": "r1-" + t["id"],
                        "document_id": d,
                        "source": x,
                        "target": y,
                        "source_lang": language + "_Deva",
                        "target_lang": "hin_Deva",
                    },
                )
            )
    docs = defaultdict(list)
    for language, d, k, r in rows:
        if not blocked.intersection(k) and k[0] != k[1]:
            docs[d].append((k, r))
    parent = {}
    owner = {}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    for language, d, k, r in rows:
        for s in k:
            parent[find(d)] = find(owner.setdefault(s, d))
    groups = defaultdict(list)
    for d in list(parent):
        groups[find(d)].append(d)
    rng = random.Random(42)
    plan = {
        "version": "phase56-r1",
        "seed": 42,
        "benchmark_ids": sorted(bench),
        "excluded_documents": sorted(banned),
        "pending": True,
        "other_rows": "quarantine",
        "inputs": inputs,
        "dev": {},
    }
    hashes = {}
    used = set()
    for language, n, m in [("bho", 228, 13), ("mai", 285, 7), ("mag", 54, 4)]:
        pool = {}
        for d in sorted(docs):
            if d in banned or len(groups[find(d)]) != 1 or language + "-hin/" not in d:
                continue
            seen = set()
            for k, r in docs[d]:
                if not seen.intersection(k):
                    pool.setdefault(d, []).append(r)
                    seen.update(k)
        names = list(pool)
        rng.shuffle(names)
        # Minimize surplus rows among subsets of exactly m independent documents.
        dp = {(0, 0): []}
        for d in names:
            for (count, size), ds in list(dp.items()):
                if count < m:
                    dp.setdefault((count + 1, size + len(pool[d])), ds + [d])
        choices = [(s, v) for (c, s), v in dp.items() if c == m and s >= n]
        require(choices)
        size, selected = min(choices)
        picks = [r for d in selected for r in pool[d]]
        # Preserve at least one row per document when trimming surplus.
        keep = {rng.choice(pool[d])["id"] for d in selected}
        drop = set(
            rng.sample([r["id"] for r in picks if r["id"] not in keep], size - n)
        )
        batch = [r for r in picks if r["id"] not in drop]
        require(len(batch) == n and len({r["document_id"] for r in batch}) == m)
        for r in batch:
            k = {norm(r[x]) for x in ("source", "target")}
            require(
                len(k) == 2
                and not k.intersection(used | blocked)
                and r["document_id"] not in banned
            )
            used.update(k)
            r["parallel"] = {
                s: [{"raw": r[s], "text": unicodedata.normalize("NFC", r[s])}]
                for s in ("source", "target")
            }
            r["parallel"] = {"flags": diagnostics(r)}
        print(language, n, m, "trimmed", size - n)
        plan["dev"][language] = [r["id"] for r in batch]
        name = language + "_Deva-hin_Deva/dev-pending.jsonl"
        path = out / "queues" / name
        path.parent.mkdir(parents=True)
        path.write_bytes(b"".join(map(encode, batch)))
        hashes[name] = sha(path.read_bytes())
    plan["sha256"] = hashes
    (out / "plan.json").write_bytes(encode(plan))
    (out / "queues/manifest.json").write_bytes(
        encode(
            {
                "format": "bhaashik.review-batches/1",
                "plan_sha256": sha(encode(plan)),
                "sha256": hashes,
            }
        )
    )
    export(out / "queues", out / "bmm-dev-r1.zip")

    if sha((out / "bmm-dev-r1.zip").read_bytes()) != EXPECTED:
        raise ValueError(
            "R1 checksum mismatch. Quarantine these outputs and verify input revisions and compression settings."
        )
    print(
        "Verified R1. Keep this directory private and use only for provisional development."
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Example: python scripts/rebuild_r1.py /private/bmm-human-sen-aligned-corpus /private/replay",
    )
    parser.add_argument(
        "corpus",
        type=Path,
        help="Extracted root containing bho-hin, mai-hin and mag-hin",
    )
    parser.add_argument(
        "output", type=Path, help="New directory outside version control"
    )
    projects = Path(__file__).resolve().parents[2]
    parser.add_argument(
        "--embed",
        type=Path,
        default=projects / "BhaashikEmbedAlign",
        help="EmbedAlign checkout with Git LFS materialized",
    )
    parser.add_argument(
        "--pyalign",
        type=Path,
        default=projects / "BhaashikPyAlign",
        help="PyAlign checkout with the dev_bundle exporter",
    )
    args = parser.parse_args()
    out = args.output.resolve()
    if any(
        (folder / ".git").is_file() or (folder / ".git/HEAD").is_file()
        for folder in (out, *out.parents)
    ):
        parser.error("Choose a private output outside Git.")
    if (
        not args.corpus.is_dir()
        or not (args.pyalign / "src/bhaashik/align/dev_bundle.py").is_file()
        or not (
            args.embed / "src/bilingual_embeddings/corpus_repair/trace.py"
        ).is_file()
    ):
        parser.error(
            "Check the extracted corpus root, --pyalign and --embed refactor checkouts."
        )
    sys.path.insert(0, str(args.pyalign.resolve() / "src"))
    try:
        out.mkdir(mode=0o700)
        inputs = trace_inputs(args.embed.resolve(), args.corpus.resolve(), out)
        select(args.corpus.resolve(), out, inputs)
    except (OSError, ValueError, ImportError) as error:
        parser.error(
            f"{error} Check the private inputs and use a fresh output directory."
        )


if __name__ == "__main__":
    main()
