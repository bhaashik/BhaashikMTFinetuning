"""Create aggregate Markdown and LaTeX research notes from a checked analysis.json."""

import argparse
import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from .analysis import LABELS, LEVELS, read_report

METRICS = {"bleu": "BLEU", "chrfpp": "chrF++", "ter": "TER"}
SYSTEMS = {"nllb": "NLLB", "indictrans2": "IndicTrans2", "copy": "Source copy"}
SIGNALS = (
    "empty",
    "source_copy",
    "reference_number_change",
    "negation_change",
    "length_outlier",
    "repeated_phrase",
)
PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=18mm]{geometry}
\usepackage{graphicx,longtable,booktabs}
\setlength{\parindent}{0pt}
\setlength{\parskip}{3pt}
\setlength{\LTpre}{2pt}
\setlength{\LTpost}{3pt}
\setlength{\tabcolsep}{4pt}
\begin{document}
\section*{Translation evaluation}
"""


def number(x):
    if x is None:
        return "NA"
    if not math.isfinite(x):
        raise ValueError("Non-finite result")
    return f"{x:.2f}"


def count(x):
    if type(x) is not int or x < 0:
        raise ValueError("Expected a nonnegative integer")
    return str(x)


def tex(text):
    return text.replace("_", r"\_").replace("%", r"\%")


class Notes:
    """Use identical rows for both formats. Accept only controlled aggregate labels."""

    def __init__(self):
        self.md = ["# Translation evaluation"]
        self.latex = [PREAMBLE]

    def text(self, message):
        self.md.append(message)
        self.latex.append(tex(message))

    def table(self, title, headings, rows):
        if not rows:
            return
        self.md.append("## " + title)
        self.md.append(
            "\n".join(
                "| " + " | ".join(row) + " |"
                for row in [headings, ["---"] * len(headings), *rows]
            )
        )

        def line(row):
            return " & ".join(map(tex, row)) + r" \\"

        self.latex.append(
            "\n".join(
                [
                    r"\subsection*{" + title + "}",
                    r"{\small\begin{longtable}{l" + "r" * (len(headings) - 1) + "}",
                    r"\toprule",
                    line(headings),
                    r"\midrule\endhead",
                    *map(line, rows),
                    r"\bottomrule\end{longtable}}",
                ]
            )
        )

    def image(self, name, caption):
        self.md.append(f"![{caption}]({name}.png)")
        self.latex.append(
            r"\begin{center}\includegraphics[width=0.96\linewidth,height=0.43\textheight,keepaspectratio]{"
            + name
            + r".png}\end{center}"
        )

    def write(self, folder):
        (folder / "summary.md").write_text("\n\n".join(self.md) + "\n", encoding="utf8")
        (folder / "summary.tex").write_text(
            "\n\n".join(self.latex + [r"\end{document}"]) + "\n", encoding="utf8"
        )


def figures(folder, items, paired):
    from matplotlib.figure import Figure

    labels = [label for label, _ in items]
    for name, fields in (
        ("scores", METRICS),
        (
            "signals",
            {
                "empty": "Empty",
                "source_copy": "Source copy",
                "reference_number_change": "Number change",
            },
        ),
    ):
        fig = Figure(figsize=(11, 2.1 + 0.55 * len(labels)), layout="constrained")
        axes = fig.subplots(1, 3, sharey=True)
        for ax, (field, title) in zip(axes, fields.items()):
            for j, (key, color, role) in enumerate(
                [
                    ("prediction", "#006960", "Candidate"),
                    ("baseline", "#a54b16", "Baseline"),
                ]
            ):
                if j and not paired:
                    continue
                vals = [
                    s[key][field]
                    if name == "scores"
                    else 100
                    * s["baseline_flags" if j else "flags"].get(field, 0)
                    / s["n"]
                    for _, s in items
                ]
                bars = ax.barh(
                    [i + (j - 0.5) * 0.36 if paired else i for i in range(len(labels))],
                    vals,
                    height=0.32,
                    color=color,
                    label=role,
                )
                ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
                ax.set_xlim(
                    0,
                    max(
                        ax.get_xlim()[1], max(vals) * 1.35, 110 if field != "ter" else 5
                    ),
                )
            ax.set_title(title, loc="left", fontweight="bold")
            ax.set_yticks(range(len(labels)), labels)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=0.2)
        axes[0].invert_yaxis()
        axes[1].legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False
        )
        fig.suptitle(
            "Corpus scores by route"
            if name == "scores"
            else "Review signals (% of rows)",
            fontsize=15,
        )
        fig.savefig(folder / (name + ".png"), dpi=200)


def reviewer_tables(doc, data, agreement, labels):
    if (
        agreement["format"] != "bhaashik.judgments/1"
        or agreement["analysis_id"] != data["analysis_id"]
    ):
        raise ValueError("Use agreement.json from this exact analysis")
    names = {key: f"R{i}" for i, key in enumerate(agreement["reviewers"], 1)}
    ratings = []
    issues = []
    for key, routes in agreement["reviewers"].items():
        for route, s in routes.items():
            if (
                s["total"] != data["routes"][route]["n"]
                or not 0 < s["reviewed"] <= s["total"]
            ):
                raise ValueError("Invalid reviewer coverage")
            for category in LABELS:
                if s["category"].get(category):
                    issues.append(
                        [
                            labels[route],
                            names[key],
                            category,
                            count(s["category"][category]),
                        ]
                    )
            for severity in LEVELS:
                if s["severity"].get(severity):
                    issues.append(
                        [
                            labels[route],
                            names[key],
                            severity,
                            count(s["severity"][severity]),
                        ]
                    )
            ratings.append(
                [
                    labels[route],
                    names[key],
                    count(s["reviewed"]),
                    count(s["with_issues"]),
                    number(s["adequacy"]),
                    number(s["fluency"]),
                ]
            )
    doc.table(
        "Reviewer coverage and mean ratings",
        ["Route", "Reader", "Rated", "With issues", "Adequacy", "Fluency"],
        ratings,
    )
    doc.table(
        "Issue counts by category and severity",
        ["Route", "Reader", "Category or severity", "Count"],
        issues,
    )
    if issues:
        doc.text(
            "Category and severity describe the same annotations. Do not add them together."
        )
    pairs = []
    for pair in agreement["comparisons"]:
        for dim in ("adequacy", "fluency"):
            a = pair[dim]
            pairs.append(
                [
                    labels[pair["route"]],
                    "/".join(names[k] for k in pair["reviewers"]),
                    dim,
                    count(a["n"]),
                    number(a["agreement"]),
                    number(a["kappa"]),
                ]
            )
    doc.table(
        "Interrater agreement",
        ["Route", "Readers", "Measure", "Overlap", "Agreement", "Kappa"],
        pairs,
    )
    doc.text(
        "Ratings use a 1 to 5 scale. Agreement is an exact-match fraction on shared ratings. Kappa is unweighted. NA indicates an undefined statistic. Verify reviewer independence and sampling before interpretation."
    )


def generate(data, folder, agreement=None, toy=False):
    doc = Notes()
    paired = data["baseline"] is not None
    if toy and data["r1"]:
        raise ValueError("R1 cannot be labeled as a toy example")
    if toy:
        doc.text("Synthetic practice only. These figures and ratings are illustrative.")
    elif data["r1"]:
        doc.text(
            "Reconstructed R1 development set. References are pending review and historical overlap is unknown. Do not report held-out performance."
        )
    elif data["system"].get("pending"):
        doc.text(
            "Development data with pending references. Review before interpreting differences."
        )
    elif not data["system"]["routes"]:
        doc.text(
            "Prediction files only. Verify split, reference status and system provenance independently."
        )
    else:
        doc.text(
            "Development evaluation. Verify the cohort and reference status before reporting."
        )
    roles = [("prediction", "Candidate", data["system"])]
    if paired:
        roles.append(("baseline", "Baseline", data["baseline"]))
    if not re.fullmatch(r"[0-9.]+", data["sacrebleu"]):
        raise ValueError("Invalid metric version")
    doc.text(
        "SacreBLEU "
        + data["sacrebleu"]
        + ". Higher BLEU and chrF++ and lower TER indicate closer reference agreement. Exact counts use normalized strings."
    )
    for _, role, system in roles:
        if system["routes"]:
            doc.text(
                f"{role} is {SYSTEMS[system['system']]}. Batch {count(system['batch_size'])}, beams {count(system['beams'])}, token limit {count(system['max_tokens'])}."
            )
    if any(
        system.get("system") == "copy" and system["routes"] for _, _, system in roles
    ):
        doc.text(
            "Source copy measures overlap only. Do not interpret this control as pretrained inference."
        )
    labels = {}
    scores, intervals, signals, design, outcomes = [], [], [], [], []
    for i, (route, s) in enumerate(data["routes"].items(), 1):
        # Avoid copying arbitrary file names, source text, tags or reviewer identifiers.
        label = (
            route.replace(" → ", " to ")
            if re.fullmatch(r"[a-z]{3}_[A-Z][a-z]{3} → [a-z]{3}_[A-Z][a-z]{3}", route)
            else f"Route {i}"
        )
        labels[route] = label
        ci = s["intervals"]
        if ci["unit"] not in ("document", "sentence") or s["n"] <= 0:
            raise ValueError("Invalid resampling metadata")
        design.append(
            [
                label,
                count(s["n"]),
                ci["unit"],
                count(ci["units"]),
                count(ci["samples"]),
                str(int(ci["seed"])),
            ]
        )
        for key, role, system in roles:
            meta = system["routes"].get(route.split(" → ")[0], {})
            status = {
                "native": "Native",
                "control": "Control",
                "proxy": "Proxy",
                None: "Unknown",
            }[meta.get("status")]
            scores.append(
                [
                    label,
                    role,
                    status,
                    *[number(s[key][m]) for m in METRICS],
                    count(s[key]["exact"]),
                ]
            )
            flags = s["flags" if key == "prediction" else "baseline_flags"]
            signals.append([label, role, *[count(flags.get(k, 0)) for k in SIGNALS]])
        for m in ("bleu", "chrfpp"):
            for key, role in (
                [("delta", "Difference")] if paired else [("prediction", "Candidate")]
            ):
                bounds = ci[m][key] if ci["samples"] else [None, None]
                intervals.append(
                    [label, METRICS[m], role, number(s[key][m]), *map(number, bounds)]
                )
        if paired:
            outcomes.append(
                [
                    label,
                    number(s["delta"]["ter"]),
                    *[
                        count(s["outcomes"].get(k, 0))
                        for k in ("higher", "tie", "lower")
                    ],
                ]
            )
    if not labels:
        raise ValueError("No routes in analysis")
    doc.table(
        "Evaluation design", ["Route", "Rows", "Unit", "Units", "Draws", "Seed"], design
    )
    doc.table(
        "Corpus results",
        ["Route", "System", "Mode", "BLEU", "chrF++", "TER", "Exact"],
        scores,
    )
    if any(row[2] == "Proxy" for row in scores):
        doc.text(
            "Proxy indicates Maithili processing for IndicTrans2. Interpret proxy directions separately from native ones."
        )
    doc.image("scores", "Corpus scores by route")
    doc.table(
        "Bootstrap intervals",
        ["Route", "Metric", "Estimate", "Value", "2.5%", "97.5%"],
        intervals,
    )
    if paired:
        doc.text(
            "Differences are candidate minus baseline on matched rows. Bounds use paired resampling. The counts below compare sentence chrF++. TER has no interval here."
        )
    doc.table(
        "Paired outcomes",
        ["Route", "TER difference", "Higher", "Tied", "Lower"],
        outcomes,
    )
    doc.text(
        "Percentile intervals are descriptive. NA means insufficient units. Few documents or draws give unstable estimates. Sentence sampling may understate within-document dependence."
    )
    doc.table(
        "Automated signals",
        ["Route", "System", "Empty", "Copy", "Number", "Negation", "Length", "Repeat"],
        signals,
    )
    doc.text(
        "Counts can overlap. Number and negation compare with the reference. Signals need manual confirmation and are not human error rates."
    )
    doc.image("signals", "Selected signals as percentages of route rows")
    if agreement is not None:
        reviewer_tables(doc, data, agreement, labels)
    else:
        doc.text("No human assessment supplied.")
    doc.text(
        "Before writing, verify permissions, checkpoints, decoding settings, metric signatures, split isolation and reviewer protocol. Archive the exact model revisions separately."
    )
    if any(s["intervals"]["unit"] == "sentence" for s in data["routes"].values()):
        doc.text(
            "Sentence-level sampling was used on at least one route. Recover document IDs before making document-level claims."
        )
    signatures = {
        tuple(sorted(s[key]["signatures"].items()))
        for s in data["routes"].values()
        for key, _, _ in roles
    }
    if len(signatures) == 1:
        for metric, signature in sorted(signatures.pop()):
            if not re.fullmatch(r"[a-zA-Z0-9:.|+-]+", signature):
                raise ValueError("Unexpected metric signature")
            doc.text(
                METRICS[metric] + " settings " + signature.replace("|", ", ") + "."
            )
    else:
        doc.text(
            "Metric settings differ. Check the individual signatures before comparing results."
        )
    doc.text("Analysis fingerprint " + data["analysis_id"] + ".")
    figures(folder, [(labels[k], s) for k, s in data["routes"].items()], paired)
    doc.write(folder)


def publish(source, output, agreement=None, toy=False):
    data = read_report(source)
    ratings = json.loads(agreement.read_bytes()) if agreement is not None else None
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a new output directory")
    output = output.resolve()
    if any(
        (p / ".git").is_file() or (p / ".git/HEAD").is_file() for p in output.parents
    ):
        raise ValueError("Choose a private folder outside Git")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir(mode=0o700)
        generate(data, stage, ratings, toy)
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Example: python -m bhaashik.publication analysis.json /private/notes --agreement agreement.json",
    )
    parser.add_argument(
        "analysis", type=Path, help="Verified analysis.json from dashboard or step 10"
    )
    parser.add_argument("output", type=Path, help="Fresh private directory outside Git")
    parser.add_argument(
        "--agreement", type=Path, help="Optional matching review-stats JSON"
    )
    parser.add_argument(
        "--toy", action="store_true", help="Label synthetic practice results"
    )
    args = parser.parse_args()
    try:
        publish(args.analysis, args.output, args.agreement, args.toy)
    except ImportError:
        parser.error("Install matplotlib>=3.7,<4 in this interpreter for PNG figures.")
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        OverflowError,
    ) as exc:
        parser.error(
            f"{exc}. Check the report version, matching reviews and private output path."
        )
    print("Created summary.md, summary.tex, scores.png and signals.png in", args.output)


if __name__ == "__main__":
    main()
