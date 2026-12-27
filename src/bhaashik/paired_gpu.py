"""Compare IndicTrans2 minus NLLB on matched GPU development runs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .baselines import SOURCES, TARGET
from .data import file_hash, read_jsonl
from .evaluation import evaluate, metrics


def load_run(folder, model):
    runtime = json.loads((folder / "runtime.json").read_bytes())
    path = folder / "report.json"
    if (
        runtime["format"] != "bhaashik.gpu-run/1"
        or not runtime.get("cuda")
        or runtime["device"] == "cpu"
    ):
        raise ValueError("Expected a CUDA model run")
    if file_hash(path) != runtime["report_sha256"]:
        raise ValueError("Report checksum mismatch")
    report = json.loads(path.read_bytes())
    if (
        report["format"] != "bhaashik.baselines/1"
        or report["split"] != "dev"
        or not report["cohort"]
        or not report["checkpoints"].get(model)
    ):
        raise ValueError("Expected development checkpoint report")
    return report, runtime


def compare(nllb, indic, output, samples=1000, seed=42):
    if output.exists():
        raise FileExistsError(output)
    left, a = load_run(nllb, "nllb")
    right, b = load_run(indic, "indictrans2")
    keys = ("pending", "cohort", "beams", "batch_size", "max_tokens")
    if any(left[k] != right[k] for k in keys):
        raise ValueError("Unmatched cohort or decoding settings")
    result = dict(
        format="bhaashik.paired-gpu/1",
        candidate="indictrans2",
        baseline="nllb",
        settings={k: left[k] for k in keys},
        runtime=dict(nllb=a, indictrans2=b),
        routes={},
    )
    pairs = {}
    for src in SOURCES:
        paths = []
        inputs = []
        for report, folder, model, tag in (
            (left, nllb, "nllb", src),
            (right, indic, "indictrans2", "mai_Deva"),
        ):
            route = report["routes"][src]
            entry = route["systems"][model]
            if (
                entry["status"] != ("native" if tag == src else "proxy")
                or entry["processor_source"] != tag
            ):
                raise ValueError(
                    "Expected native NLLB and explicit Maithili processing for IndicTrans2"
                )
            path = folder / src / (model + ".jsonl")
            if file_hash(path) != entry["sha256"]:
                raise ValueError("Prediction checksum mismatch")
            rows = read_jsonl(path, predictions=True)
            if len(rows) != route["rows"] or any(
                not r.get("document_id")
                or (r["source_lang"], r["target_lang"]) != (src, TARGET)
                for r in rows
            ):
                raise ValueError("Invalid route, document or row count")
            paths.append(path)
            inputs.append(route["input_sha256"])
        if inputs[0] != inputs[1]:
            raise ValueError("Different development inputs")
        pairs[src] = (
            paths,
            inputs[0],
            entry["status"],
            metrics([r["source"] for r in rows], [r["target"] for r in rows]),
        )
    with TemporaryDirectory() as tmp:
        for src, ((base, candidate), digest, status, control) in pairs.items():
            report = evaluate(
                candidate,
                Path(tmp) / (src + ".json"),
                baseline=base,
                samples=samples,
                seed=seed,
            )
            result["routes"][src] = dict(
                dev_sha256=digest,
                indictrans2_status=status,
                copy=control,
                rows=report["n"],
                indictrans2=report["scores"],
                indictrans2_sha256=report["input_sha256"],
                **report["paired_bootstrap"],
            )
    with output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("nllb", "indic", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    print(json.dumps(compare(**vars(parser.parse_args()))["routes"], indent=2))
