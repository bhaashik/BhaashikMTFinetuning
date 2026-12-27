"""Run matched BMM development controls and local translation checkpoints."""

import argparse
import json
from pathlib import Path
import tempfile
from .data import read_jsonl, write_json, file_hash
from .evaluation import metrics
from .model_comparisons import (
    INDICTRANS2_LANGS,
    run_indictrans2_dev,
    _write_predictions,
)
from .modeling import translate

SOURCES = ("bho_Deva", "mai_Deva", "mag_Deva")
TARGET = "hin_Deva"


def development(root):
    """Read only dev. Accept frozen pending queues or the reviewed recipe bundle."""
    result = {}
    pending = (root / "manifest.json").exists()
    if pending:
        manifest = json.loads((root / "manifest.json").read_bytes())
        if manifest.get("format") != "bhaashik.review-batches/1":
            raise ValueError("Expected review queues")
        cohort = manifest["plan_sha256"]
    else:
        cohort = None
    for src in SOURCES:
        route = src + "-" + TARGET
        if pending:
            name = route + "/dev-pending.jsonl"
            path = root / name
            expected = manifest["sha256"][name]
        else:
            config = json.loads((root / route / "config.json").read_bytes())
            path = root / route / "dev.jsonl"
            expected = config["split_sha256"]["dev"]
            if cohort is None:
                cohort = config["release_sha256"]
            if not cohort or config["release_sha256"] != cohort:
                raise ValueError("Mixed releases")
        if file_hash(path) != expected:
            raise ValueError("Dev checksum mismatch")
        rows = read_jsonl(path)
        if any(
            (r.get("source_lang"), r.get("target_lang")) != (src, TARGET) for r in rows
        ):
            raise ValueError("Mismatched development direction")
        result[src] = (path, rows)
    return result, cohort, pending


def checkpoint(folder):
    if not folder.is_dir() or not (folder / "config.json").is_file():
        raise ValueError("Supply a local checkpoint with config.json")
    files = {
        p.relative_to(folder).as_posix(): file_hash(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
        and p.suffix
        in (".bin", ".safetensors", ".model", ".json", ".py", ".txt", ".spm")
    }
    if not any(k.endswith((".bin", ".safetensors")) for k in files):
        raise ValueError("Missing model weights")
    return files


def run(
    root,
    output,
    *,
    nllb=None,
    indic=None,
    proxy=None,
    allow_code=False,
    beams=4,
    batch_size=4,
    limit=256,
):
    if output.exists():
        raise FileExistsError(output)
    if min(beams, batch_size, limit) < 1:
        raise ValueError("Invalid decoding options")
    if indic and not allow_code:
        raise ValueError("Explicit consent required for custom IndicTrans2 code")
    if proxy and (
        not indic or proxy not in INDICTRANS2_LANGS or proxy in (TARGET, "eng_Latn")
    ):
        raise ValueError("Choose an Indic source proxy distinct from Hindi")
    dev, cohort, pending = development(root)
    report = dict(
        format="bhaashik.baselines/1",
        cohort=cohort,
        pending=pending,
        split="dev",
        beams=beams,
        batch_size=batch_size,
        max_tokens=limit,
        routes={},
        checkpoints={
            k: checkpoint(p) for k, p in (("nllb", nllb), ("indictrans2", indic)) if p
        },
    )
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "out"
        stage.mkdir()
        for src, (path, rows) in dev.items():
            route = stage / src
            route.mkdir()
            results = {}
            report["routes"][src] = dict(
                input_sha256=file_hash(path), rows=len(rows), systems=results
            )
            for system in ("copy", "nllb", "indictrans2"):
                processing = src
                dest = route / (system + ".jsonl")
                if system == "copy":
                    _write_predictions(rows, [r["source"] for r in rows], dest)
                elif system == "nllb":
                    if not nllb:
                        continue
                    translate(
                        str(nllb),
                        src,
                        TARGET,
                        path,
                        dest,
                        batch_size=batch_size,
                        max_length=limit,
                        max_new_tokens=limit,
                        beams=beams,
                    )
                else:
                    if not indic:
                        continue
                    if src not in INDICTRANS2_LANGS:
                        if not proxy:
                            results[system] = {"status": "unsupported-native"}
                            continue
                        processing = proxy
                    run_indictrans2_dev(
                        path,
                        dest,
                        processing,
                        TARGET,
                        model_id=str(indic),
                        batch_size=batch_size,
                        allow_remote_code=allow_code,
                        beams=beams,
                        token_limit=limit,
                    )
                if system == "indictrans2":
                    sidecar = Path(str(dest) + ".manifest.json")
                    if sidecar.exists():
                        record = json.loads(sidecar.read_bytes())
                        record.update(
                            corpus_source=src,
                            processor_source=processing,
                            proxy=src != processing,
                            token_limit=limit,
                        )
                        write_json(sidecar, record)
                predictions = read_jsonl(dest, predictions=True)
                if len(predictions) != len(rows) or any(
                    any(
                        a.get(k) != b.get(k)
                        for k in (
                            "id",
                            "source",
                            "target",
                            "document_id",
                            "source_lang",
                            "target_lang",
                        )
                    )
                    for a, b in zip(rows, predictions)
                ):
                    raise ValueError("System changed development records")
                results[system] = dict(
                    status=(
                        "control"
                        if system == "copy"
                        else ("native" if processing == src else "proxy")
                    ),
                    processor_source=processing,
                    sha256=file_hash(dest),
                    scores=metrics(
                        [r["prediction"] for r in predictions],
                        [r["target"] for r in rows],
                    ),
                )
        write_json(stage / "report.json", report)
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--nllb", type=Path)
    parser.add_argument("--indic", type=Path)
    parser.add_argument("--proxy")
    parser.add_argument("--allow-code", action="store_true")
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=256)
    print(json.dumps(run(**vars(parser.parse_args()))["routes"], indent=2))


if __name__ == "__main__":
    main()
