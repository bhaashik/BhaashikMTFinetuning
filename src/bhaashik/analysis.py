"""Private, offline MT diagnostics. Run python -m bhaashik.analysis --help."""

import argparse
import hashlib
import itertools
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from importlib.resources import files
from pathlib import Path

import numpy as np
import sacrebleu
from sacrebleu.metrics import BLEU, CHRF, TER

from .data import file_hash, normalized, read_jsonl
from .evaluation import metrics, triage

VERSION = "bhaashik.analysis/1"
LABELS = [
    "Mistranslation",
    "Omission",
    "Addition",
    "Untranslated",
    "Wrong language",
    "Negation",
    "Number or unit",
    "Name or term",
    "Gender or agreement",
    "Case or postposition",
    "Tense or aspect",
    "Word order",
    "Register",
    "Fluency",
    "Repetition",
    "Script or spelling",
    "Punctuation",
    "Reference problem",
    "Source or alignment problem",
    "Other",
]
LEVELS = ["Minor", "Major", "Critical"]
META = ("source", "target", "source_lang", "target_lang", "document_id", "domain")
R1 = "0fc8c60c504128a700edeaa147a6cbb88daa28edc7e8ef1e2a7251973ce95a41"
CHRFPP = CHRF(word_order=2)


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def save(path, text):
    path = Path(path).resolve()
    if any((p / ".git").is_file() or (p / ".git/HEAD").is_file() for p in path.parents):
        raise ValueError("Choose a private output directory outside Git")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        f.write(text)


def edits(reference, prediction):
    """Minimum whitespace-token edits. Prefer a substitution when tied."""
    a, b = reference.split(), prediction.split()
    if (len(a) + 1) * (len(b) + 1) > 4_000_000:
        raise ValueError(
            "Segment too long for word alignment. Check sentence boundaries."
        )
    back = [bytearray([2] * (len(b) + 1))]
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        direction = bytearray([1])
        for j, y in enumerate(b, 1):
            costs = (prev[j - 1] + int(x != y), prev[j] + 1, row[-1] + 1)
            row.append(min(costs))
            direction.append(costs.index(row[-1]))
        back.append(direction)
        prev = row
    i, j = len(a), len(b)
    result = []
    while i or j:
        op = back[i][j]
        x = a[i - 1] if op != 2 else ""
        y = b[j - 1] if op != 1 else ""
        result.append(("same" if x == y else ("replace", "delete", "insert")[op], x, y))
        i -= op != 2
        j -= op != 1
    return result[::-1]


def numbers(s):
    return Counter(
        re.findall(
            r"\d+",
            "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in s),
        )
    )


def diagnose(row):
    src, ref, hyp = (normalized(row[k]) for k in ("source", "target", "prediction"))
    flags = set(filter(None, triage(row).split(";")))
    tokens = hyp.split()
    if hyp == src:
        flags.add("source_copy")
    if src == ref:
        flags.add("reference_equals_source")
    if numbers(hyp) != numbers(ref):
        flags.add("reference_number_change")
    if re.findall(r"[?!.।॥]+", ref) != re.findall(r"[?!.।॥]+", hyp):
        flags.add("punctuation_change")
    if "\ufffd" in hyp or any(unicodedata.category(c) == "Cc" for c in hyp):
        flags.add("encoding")
    if re.search(r"<(?:unk|pad|s|/s)>|__[a-z]{2,3}__|[a-z]{3}_[A-Z][a-z]{3}", hyp):
        flags.add("model_token")
    if any(
        tokens[i : i + n] == tokens[i + n : i + 2 * n]
        for n in range(1, 5)
        for i in range(len(tokens) - 2 * n + 1)
    ):
        flags.add("repeated_phrase")
    if row.get("target_lang", "").endswith("_Deva"):
        letters = [c for c in hyp if c.isalpha()]
        if (
            letters
            and sum("\u0900" <= c <= "\u097f" for c in letters) < len(letters) / 2
        ):
            flags.add("low_devanagari")
    if row.get("target_lang") == "hin_Deva":

        def negation(s):
            return bool(
                set(re.split(r"[\s,।!?;.:]+", s))
                & {"न", "नहीं", "नही", "मत", "बिना", "ना"}
            )

        if negation(ref) != negation(hyp):
            flags.add("negation_change")
    if hyp and hyp != ref and set(tokens).isdisjoint(ref.split()):
        flags.add("no_word_overlap")
    if hyp == ref:
        flags.discard("repeated_phrase")
    return sorted(flags)


def bootstrap(rows, keys, samples, seed):
    """Aggregate additive SacreBLEU 2.4.3 statistics by document before resampling."""
    docs = [r.get("document_id") for r in rows]
    if any(docs) and not all(docs):
        raise ValueError("Include document_id on all rows or none within each route")
    by_doc = all(docs)
    units = docs if by_doc else [r["id"] for r in rows]
    names = list(dict.fromkeys(units))
    n = len(names)
    out = {
        "unit": "document" if by_doc else "sentence",
        "units": n,
        "samples": samples,
        "seed": seed,
    }
    if n < 2:
        out.update(samples=0, warning="One independent unit. Intervals unavailable.")
        return out
    if not by_doc:
        out["warning"] = "Sentence resampling may understate document dependence."
    elif n < 10:
        out["warning"] = "Few documents. Intervals can be unstable."
    idx = {name: i for i, name in enumerate(names)}
    refs = [r["target"] for r in rows]
    for name, metric in (
        ("bleu", BLEU(tokenize="13a")),
        ("chrfpp", CHRF(word_order=2)),
    ):
        totals = []
        for key in keys:
            stats = np.asarray(
                metric._extract_corpus_statistics([r[key] for r in rows], [refs]),
                dtype=np.int64,
            )
            groups = np.zeros((n, stats.shape[1]), dtype=np.int64)
            np.add.at(groups, [idx[u] for u in units], stats)
            totals.append(groups)
        # Reuse identical draws for both metrics and both systems.
        rng = np.random.default_rng(seed)
        values = []
        for _ in range(samples):
            counts = np.bincount(rng.integers(0, n, n), minlength=n)
            values.append(
                [
                    metric._compute_score_from_stats((counts @ g).tolist()).score
                    for g in totals
                ]
            )
        a = np.array(values)
        out[name] = {
            k: np.percentile(a[:, i], [2.5, 97.5]).tolist() for i, k in enumerate(keys)
        }
        if len(keys) == 2:
            out[name]["delta"] = np.percentile(a[:, 0] - a[:, 1], [2.5, 97.5]).tolist()
    return out


def scores(rows, key):
    refs = [r["target"] for r in rows]
    hyps = [r[key] for r in rows]
    result = metrics(hyps, refs)
    ter = TER()
    result["ter"] = ter.corpus_score(hyps, [refs]).score
    result["signatures"]["ter"] = str(ter.get_signature())
    result["exact"] = sum(normalized(x) == normalized(y) for x, y in zip(hyps, refs))
    return result


def segments(rows, paired):
    repeat = Counter(normalized(r["prediction"]) for r in rows)
    if paired:
        base_repeat = Counter(normalized(r["baseline"]) for r in rows)
    for r in rows:
        r["flags"] = diagnose(r)
        if r["prediction"] and repeat[normalized(r["prediction"])] > 1:
            r["flags"].append("duplicate_output")
        r["edits"] = edits(normalized(r["target"]), normalized(r["prediction"]))
        r["score"] = CHRFPP.sentence_score(r["prediction"], [r["target"]]).score
        if paired:
            r["baseline_flags"] = diagnose({**r, "prediction": r["baseline"]})
            if r["baseline"] and base_repeat[normalized(r["baseline"])] > 1:
                r["baseline_flags"].append("duplicate_output")
            r["base_score"] = CHRFPP.sentence_score(r["baseline"], [r["target"]]).score
            r["delta"] = r["score"] - r["base_score"]
        length = len(r["source"].split())
        r["length"] = (
            "1–10"
            if length <= 10
            else "11–20"
            if length <= 20
            else "21–40"
            if length <= 40
            else "41+"
        )


def summarize(rows, paired, samples, seed):
    segments(rows, paired)
    keys = ["prediction", "baseline"] if paired else ["prediction"]
    result = {k: scores(rows, k) for k in keys}
    result["intervals"] = bootstrap(rows, keys, samples, seed)
    result["flags"] = dict(Counter(f for r in rows for f in r["flags"]).most_common())
    if paired:
        result["baseline_flags"] = dict(
            Counter(f for r in rows for f in r["baseline_flags"])
        )
    ops = Counter((op, x, y) for r in rows for op, x, y in r["edits"] if op != "same")
    result["frequent_edits"] = [[*op, n] for op, n in ops.most_common(50)]
    result["edit_counts"] = dict(Counter(op for r in rows for op, _, _ in r["edits"]))
    result["word_edits_per_100"] = (
        100
        * sum(ops.values())
        / sum(len(normalized(r["target"]).split()) for r in rows)
    )
    result["n"] = len(rows)
    if paired:
        result["delta"] = {
            k: result["prediction"][k] - result["baseline"][k]
            for k in ("bleu", "chrfpp", "ter")
        }
        result["outcomes"] = dict(
            Counter(
                "higher"
                if r["delta"] > 1e-8
                else "lower"
                if r["delta"] < -1e-8
                else "tie"
                for r in rows
            )
        )
    result["slices"] = {}
    for field in ("length", "domain", "document_id", "provenance"):
        groups = defaultdict(list)
        for r in rows:
            groups[r.get(field, "Unspecified")].append(r)
        result["slices"][field] = [
            dict(
                name=name,
                n=len(group),
                flagged=sum(bool(r["flags"]) for r in group),
                **{
                    k: CHRFPP.corpus_score(
                        [r[k] for r in group], [[r["target"] for r in group]]
                    ).score
                    for k in keys
                },
            )
            for name, group in sorted(groups.items())
        ]
    return result


def load(path, system):
    if path.is_file():
        if path.suffix == ".zip":
            raise ValueError(
                "Extract the private trial ZIP first, then select a model folder"
            )
        return read_jsonl(path, True), {
            "system": system or path.stem,
            "sha256": file_hash(path),
            "routes": {},
        }
    if not path.is_dir():
        raise FileNotFoundError(path)
    report = path / "report.json"
    runtime = path / "runtime.json"
    if runtime.exists() and json.loads(runtime.read_bytes())[
        "report_sha256"
    ] != file_hash(report):
        raise ValueError("Run report checksum mismatch")
    obj = json.loads(report.read_bytes())
    if (
        obj["format"] != "bhaashik.baselines/1"
        or obj["split"] != "dev"
        or not obj["cohort"]
    ):
        raise ValueError("Expected a development run with a cohort")
    if not system:
        raise ValueError("For a run folder select --system or --baseline-system")
    info = {
        k: obj[k] for k in ("cohort", "beams", "max_tokens", "batch_size", "pending")
    }
    info.update(system=system, sha256=file_hash(report), routes={})
    rows = []
    if info["cohort"] == R1 and (
        not info["pending"]
        or set(obj["routes"])
        != {
            "bho_Deva",
            "mai_Deva",
            "mag_Deva",
        }
    ):
        raise ValueError("R1 requires all three pending routes")
    for src, route in obj["routes"].items():
        if not re.fullmatch("[a-z]{3}_[A-Z][a-z]{3}", src):
            raise ValueError("Invalid route")
        entry = route["systems"][system]
        status = entry["status"]
        tag = entry.get("processor_source")
        if status == "unsupported-native":
            raise ValueError(
                "Missing route. Analyze individual prediction files or use a complete run."
            )
        if system not in ("copy", "nllb", "indictrans2"):
            raise ValueError("Unknown system")
        expected = (
            "control"
            if system == "copy"
            else "proxy"
            if system == "indictrans2" and src != "mai_Deva"
            else "native"
        )
        if status != expected or tag != ("mai_Deva" if expected == "proxy" else src):
            raise ValueError("Inconsistent native, proxy or control metadata")
        data = path / src / (system + ".jsonl")
        if file_hash(data) != entry["sha256"]:
            raise ValueError("Prediction checksum mismatch")
        batch = read_jsonl(data, True)
        if len(batch) != route["rows"] or any(
            r.get("source_lang") != src
            or r.get("target_lang") != "hin_Deva"
            or not r.get("document_id")
            for r in batch
        ):
            raise ValueError("Route, document or row count mismatch")
        if system == "copy" and any(r["prediction"] != r["source"] for r in batch):
            raise ValueError("Invalid source-copy control")
        if info["cohort"] == R1:
            expected_counts = {
                "bho_Deva": (228, 13),
                "mai_Deva": (285, 7),
                "mag_Deva": (54, 4),
            }
            if (len(batch), len({r["document_id"] for r in batch})) != expected_counts[
                src
            ]:
                raise ValueError("R1 document or row count mismatch")
        rows.extend(batch)
        info["routes"][src] = {
            "status": status,
            "processor": tag,
            "input": route["input_sha256"],
            "sha256": entry["sha256"],
        }
    if not rows:
        raise ValueError("Empty run")
    return rows, info


def build(
    path, baseline=None, system=None, baseline_system=None, samples=1000, seed=42
):
    if samples < 1:
        raise ValueError("Use positive bootstrap samples")
    rows, info = load(path, system)
    other = None
    if baseline:
        if path.is_dir() != baseline.is_dir():
            raise ValueError("Compare two prediction files or two run folders")
        base, other = load(baseline, baseline_system)
        for k in ("cohort", "beams", "max_tokens", "batch_size", "pending"):
            if info.get(k) != other.get(k):
                raise ValueError(f"Unmatched {k}")
        if {k: v["input"] for k, v in info["routes"].items()} != {
            k: v["input"] for k, v in other["routes"].items()
        }:
            raise ValueError("Different input hashes")
        lookup = {r["id"]: r for r in base}
        if len(lookup) != len(base) or set(lookup) != {r["id"] for r in rows}:
            raise ValueError("Baseline IDs must match exactly")
    elif baseline_system:
        raise ValueError("Supply --baseline with --baseline-system")
    routes = defaultdict(list)
    seen = set()
    for item in rows:
        r = {k: item[k] for k in (*META, "id", "prediction") if k in item}
        if r["id"] in seen:
            raise ValueError("Duplicate ID across routes")
        seen.add(r["id"])
        if baseline:
            b = lookup[r["id"]]
            if any(r.get(k) != b.get(k) for k in META):
                raise ValueError("Baseline content or metadata mismatch")
            r["baseline"] = b["prediction"]
        parallel = item.get("parallel")
        r["provenance"] = (
            "Unavailable"
            if not parallel
            else "Warnings"
            if parallel.get("flags")
            else "Unflagged"
        )
        r["route"] = r.get("source_lang", "?") + " → " + r.get("target_lang", "?")
        routes[r["route"]].append(r)
    body = {
        "format": VERSION,
        "system": info,
        "baseline": other,
        "labels": LABELS,
        "levels": LEVELS,
        "sacrebleu": sacrebleu.__version__,
        "r1": info.get("cohort") == R1,
        "routes": {
            k: summarize(v, bool(baseline), samples, seed)
            for k, v in sorted(routes.items())
        },
        "rows": [r for v in routes.values() for r in v],
    }
    return dict(body, analysis_id=digest(body))


def read_report(path):
    data = json.loads(path.read_bytes())
    identity = data.pop("analysis_id")
    if data["format"] != VERSION or identity != digest(data):
        raise ValueError(
            "Analysis checksum or version mismatch. Rebuild from predictions."
        )
    data["analysis_id"] = identity
    return data


def render(data):
    template = files("bhaashik").joinpath("analysis.html").read_text(encoding="utf8")
    return template.replace("__ANALYSIS__", encode(data).replace("<", "\\u003c"))


def kappa(pairs):
    n = len(pairs)
    if not n:
        return {"n": 0, "agreement": None, "kappa": None}
    left, right = map(Counter, zip(*pairs))
    po = sum(x == y for x, y in pairs) / n
    pe = sum(left[x] * right[x] for x in left) / n**2
    return {"n": n, "agreement": po, "kappa": (po - pe) / (1 - pe) if pe != 1 else None}


def reviews(data, paths):
    population = {r["id"]: r for r in data["rows"]}
    people = {}
    result = {
        "format": "bhaashik.judgments/1",
        "analysis_id": data["analysis_id"],
        "reviewers": {},
        "comparisons": [],
    }
    for path in paths:
        review = json.loads(path.read_bytes())
        if (
            review["format"] != "bhaashik.review/1"
            or review["analysis_id"] != data["analysis_id"]
        ):
            raise ValueError("Review belongs to another analysis")
        name = review["reviewer"].strip()
        if not name or name in people:
            raise ValueError("Use distinct nonempty reviewer names")
        records = {}
        for r in review["items"]:
            rid = r["id"]
            if rid not in population or rid in records:
                raise ValueError("Unknown or duplicate review ID")
            if any(
                type(r[k]) is not int or not 1 <= r[k] <= 5
                for k in ("adequacy", "fluency")
            ):
                raise ValueError("Rate adequacy and fluency 1–5")
            if not isinstance(r["issues"], list):
                raise TypeError("Invalid issue list")
            for issue in r["issues"]:
                if issue["category"] not in LABELS or issue["severity"] not in LEVELS:
                    raise ValueError("Invalid category or severity")
                if (
                    issue["side"] not in ("source", "target", "prediction")
                    or issue["span"] not in population[rid][issue["side"]]
                ):
                    raise ValueError("Evidence span must occur in the selected text")
            if not all(isinstance(r[k], str) for k in ("notes", "correction")):
                raise ValueError("Invalid notes or correction")
            records[rid] = r
        if not records:
            raise ValueError("No completed reviews")
        people[name] = records
        summary = result["reviewers"][name] = {}
        for route, stats in data["routes"].items():
            part = [
                r for rid, r in records.items() if population[rid]["route"] == route
            ]
            if not part:
                continue
            signal_review = {}
            for flag in stats["flags"]:
                flagged = [r for r in part if flag in population[r["id"]]["flags"]]
                signal_review[flag] = {
                    "reviewed": len(flagged),
                    "with_any_issue": sum(bool(r["issues"]) for r in flagged),
                }
            summary[route] = dict(
                signal_review=signal_review,
                reviewed=len(part),
                total=stats["n"],
                with_issues=sum(bool(r["issues"]) for r in part),
                **{
                    k: statistics.mean(r[k] for r in part)
                    for k in ("adequacy", "fluency")
                },
                **{
                    k: dict(Counter(i[k] for r in part for i in r["issues"]))
                    for k in ("category", "severity")
                },
            )
    for a, b in itertools.combinations(people, 2):
        x, y = people[a], people[b]
        for route in data["routes"]:
            ids = sorted(
                i for i in x.keys() & y.keys() if population[i]["route"] == route
            )
            pairs = [(x[i], y[i]) for i in ids]

            def severity(r):
                return max(
                    [LEVELS.index(i["severity"]) + 1 for i in r["issues"]], default=0
                )

            def tags(r):
                return sorted((i["category"], i["severity"]) for i in r["issues"])

            result["comparisons"].append(
                dict(
                    reviewers=[a, b],
                    route=route,
                    categories={
                        label: kappa(
                            [
                                (
                                    any(i["category"] == label for i in u["issues"]),
                                    any(i["category"] == label for i in v["issues"]),
                                )
                                for u, v in pairs
                            ]
                        )
                        for label in LABELS
                        if any(
                            i["category"] == label
                            for pair in pairs
                            for r in pair
                            for i in r["issues"]
                        )
                    },
                    worst_severity=kappa(
                        [(severity(u), severity(v)) for u, v in pairs]
                    ),
                    **{
                        k: kappa([(u[k], v[k]) for u, v in pairs])
                        for k in ("adequacy", "fluency")
                    },
                    adjudicate=[
                        i
                        for i in ids
                        if tags(x[i]) != tags(y[i])
                        or any(x[i][k] != y[i][k] for k in ("adequacy", "fluency"))
                    ],
                )
            )
    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use private output paths outside repositories. No model or network required.",
    )
    subs = parser.add_subparsers(dest="command", required=True)
    for name, description in [
        (
            "evaluate",
            "Score a prediction JSONL or an extracted model folder. Write private JSON.",
        ),
        (
            "dashboard",
            "Evaluate and write both private JSON and an offline HTML review dashboard.",
        ),
        ("visualize", "Render an existing analysis JSON as an offline HTML dashboard."),
        (
            "reviews",
            "Summarize saved reviews and calculate agreement per language route.",
        ),
    ]:
        p = subs.add_parser(name, help=description, description=description)
        p.add_argument(
            "input",
            type=Path,
            help="Analysis JSON"
            if name in ("reviews", "visualize")
            else "Prediction JSONL or directory with report.json",
        )
        p.add_argument(
            "output",
            type=Path,
            help="New directory for dashboard, otherwise a new file",
        )
        if name == "reviews":
            p.add_argument(
                "files",
                nargs="+",
                type=Path,
                help="Reviewer JSON exports from this dashboard",
            )
        if name in ("evaluate", "dashboard"):
            p.add_argument(
                "--baseline", type=Path, help="Matched baseline JSONL or run folder"
            )
            for option in ("--system", "--baseline-system"):
                p.add_argument(
                    option,
                    choices=["copy", "nllb", "indictrans2"],
                    help="Required for the corresponding model folder",
                )
            p.add_argument(
                "--samples",
                type=int,
                default=1000,
                help="Bootstrap repetitions per route (default 1000)",
            )
            p.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError("Output exists. Choose a fresh destination.")
        if args.command in ("evaluate", "dashboard"):
            data = build(
                args.input,
                args.baseline,
                args.system,
                args.baseline_system,
                args.samples,
                args.seed,
            )
            if args.command == "dashboard":
                html = render(data)
                save(args.output / "analysis.json", encode(data))
                save(args.output / "index.html", html)
            else:
                save(args.output, encode(data))
            for route, s in data["routes"].items():
                print(
                    f"{route}   {s['n']} rows   BLEU {s['prediction']['bleu']:.2f}   chrF++ {s['prediction']['chrfpp']:.2f}   TER {s['prediction']['ter']:.2f}"
                )
        else:
            data = read_report(args.input)
            save(
                args.output,
                render(data)
                if args.command == "visualize"
                else encode(reviews(data, args.files)),
            )
        print("Private output", args.output)
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as e:
        parser.error(f"{e}. Check the input schema, matched cohort and destination.")


if __name__ == "__main__":
    main()
