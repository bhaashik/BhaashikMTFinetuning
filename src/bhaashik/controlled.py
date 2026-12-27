"""Run fixed-update bilingual and multilingual NLLB LoRA comparisons on reviewed data."""

import argparse
from pathlib import Path
import json
import re
from .baselines import SOURCES, TARGET, development, run
from .data import file_hash, read_jsonl, write_json, audit
from .modeling import train, translate
from .evaluation import metrics
from .release import keys


def controlled(root, output, *, steps, seed=42, limit=128, beams=4, quality="all"):
    if output.exists():
        raise FileExistsError(output)
    if min(steps, limit, beams) < 1 or seed < 0 or quality not in ("all", "consistent"):
        raise ValueError("Invalid experiment settings")
    dev, cohort, pending = development(root)
    if pending:
        raise ValueError("Training requires reviewed recipes")
    configs = {}
    training = {}
    excluded = {}
    dev_keys = {k for _, rows in dev.values() for r in rows for k in keys(r)}
    ids = set()
    for src in SOURCES:
        folder = root / (src + "-" + TARGET)
        cfg = json.loads((folder / "config.json").read_bytes())
        path = folder / "train.jsonl"
        if file_hash(path) != cfg["split_sha256"]["train"] or (
            cfg["src_lang"],
            cfg["tgt_lang"],
        ) != (src, TARGET):
            raise ValueError("Training input or direction mismatch")
        if cfg["mode"] != "lora" or cfg.get("resume_from_checkpoint"):
            raise ValueError("Expected fresh LoRA runs")
        shared = {
            k: cfg[k]
            for k in (
                "model",
                "revision",
                "batch_size",
                "gradient_accumulation_steps",
                "learning_rate",
                "precision",
                "gradient_checkpointing",
                "lora_rank",
            )
        }
        if configs and shared != configs[SOURCES[0]]:
            raise ValueError("Mismatched experiment parameters")
        configs[src] = shared
        training[src] = []
        excluded[src] = []
        for r in read_jsonl(path):
            if (
                r["id"] in ids
                or keys(r) & dev_keys
                or (r["source_lang"], r["target_lang"]) != (src, TARGET)
            ):
                raise ValueError("Duplicate, overlapping or misrouted training row")
            ids.add(r["id"])
            a, b = r["source"], r["target"]
            if quality == "consistent" and (
                max(len(a), len(b)) > 3 * min(len(a), len(b))
                or sorted(re.findall(r"\d+", a)) != sorted(re.findall(r"\d+", b))
            ):
                excluded[src].append(r["id"])
            else:
                training[src].append(r)
        if not training[src]:
            raise ValueError("Empty training route")
    model = Path(shared["model"])
    if not model.is_dir():
        raise ValueError("Use the same local NLLB checkpoint for all runs")
    output.mkdir()
    baseline = run(root, output / "untouched", nllb=model, limit=limit, beams=beams)
    report = dict(
        release_sha256=cohort,
        seed=seed,
        steps_per_run=steps,
        training_rows={src: len(rows) for src, rows in training.items()},
        decoding=dict(beams=beams, token_limit=limit),
        baseline_sha256=file_hash(output / "untouched" / "report.json"),
        quality=quality,
        excluded=excluded,
        results={},
    )
    for name in (*SOURCES, "multilingual"):
        routes = SOURCES if name == "multilingual" else (name,)
        job = output / name
        job.mkdir()
        paths = {}
        for split in ("train", "dev"):
            path = paths[split] = job / (split + ".jsonl")
            with path.open("x", encoding="utf8") as stream:
                for src in routes:
                    for r in (training[src] if split == "train" else dev[src][1]):
                        print(json.dumps(r, ensure_ascii=False), file=stream)
        checks = audit(paths, reject_within_split_duplicates=True)
        config = dict(
            shared,
            src_lang=routes[0],
            tgt_lang=TARGET,
            mode="lora",
            seed=seed,
            max_steps=steps,
            max_length=limit,
            train_file=str(paths["train"].resolve()),
            dev_file=str(paths["dev"].resolve()),
            output_dir=str((job / "model").resolve()),
            split_sha256=checks["sha256"],
            reject_within_split_duplicates=True,
        )
        write_json(job / "config.json", config)
        train(job / "config.json")
        report["results"][name] = {}
        for src in routes:
            dest = job / (src + ".jsonl")
            translate(
                str(job / "model"),
                src,
                TARGET,
                dev[src][0],
                dest,
                beams=beams,
                max_length=limit,
                max_new_tokens=limit,
            )
            rows = read_jsonl(dest, predictions=True)
            if [r["id"] for r in rows] != [r["id"] for r in dev[src][1]]:
                raise ValueError("Prediction IDs changed")
            scores = metrics(
                [r["prediction"] for r in rows], [r["target"] for r in rows]
            )
            before = baseline["routes"][src]["systems"]["nllb"]["scores"]
            report["results"][name][src] = dict(
                scores=scores,
                delta={k: scores[k] - before[k] for k in ("bleu", "chrfpp")},
                sha256=file_hash(dest),
            )
    write_json(output / "comparison.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--beams", default=4, type=int)
    parser.add_argument("--limit", default=128, type=int)
    parser.add_argument("--quality", choices=("all", "consistent"), default="all")
    controlled(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
