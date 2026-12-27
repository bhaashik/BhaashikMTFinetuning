"""Generate per-language LoRA inputs only from a verified, frozen reviewed release."""

import argparse
import json
from pathlib import Path
import re
import tempfile
from .data import audit, file_hash, read_jsonl, write_json
from .release import keys, SPLITS


def recipes(folder, output, model, revision=None, precision="fp32"):
    if output.exists():
        raise FileExistsError(output)
    if not Path(model).is_dir() and not re.fullmatch("[a-fA-F0-9]{40}", revision or ""):
        raise ValueError(
            "Supply a local checkpoint directory or a pinned model revision"
        )
    if precision not in ("fp32", "fp16", "bf16"):
        raise ValueError("Invalid precision")
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if (
        manifest.get("format") != "bhaashik.release/1"
        or manifest.get("mode") != "reviewed"
        or not manifest.get("frozen_sha256")
    ):
        raise ValueError("Require a frozen reviewed release")
    files = {s: folder / (s + ".jsonl") for s in SPLITS}
    if audit(files, reject_within_split_duplicates=True) != manifest["audit"]:
        raise ValueError("Release audit mismatch")
    routes = {}
    seen = set()
    for split, path in files.items():
        local = set()
        for row in read_jsonl(path):
            local.update(keys(row))
            route = (row["source_lang"], row["target_lang"])
            routes.setdefault(route, {s: [] for s in SPLITS})[split].append(row)
        if seen & local:
            raise ValueError("Cross-split overlap")
        seen.update(local)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        for (src, tgt), parts in sorted(routes.items()):
            if not all(parts.values()):
                raise ValueError(f"Missing split for {src} to {tgt}")
            name = src + "-" + tgt
            dest = output.resolve() / name
            root = stage / name
            root.mkdir()
            for s, items in parts.items():
                (root / (s + ".jsonl")).write_bytes(
                    b"".join(
                        json.dumps(r, ensure_ascii=False, sort_keys=True).encode()
                        + b"\n"
                        for r in items
                    )
                )
            config = dict(
                model=str(Path(model).resolve()) if Path(model).is_dir() else model,
                revision=revision,
                src_lang=src,
                tgt_lang=tgt,
                seed=manifest["seed"],
                train_file=str(dest / "train.jsonl"),
                dev_file=str(dest / "dev.jsonl"),
                output_dir=str(dest / "run"),
                mode="lora",
                precision=precision,
                epochs=3,
                learning_rate=0.0002,
                batch_size=1,
                gradient_accumulation_steps=16,
                gradient_checkpointing=True,
                max_length=128,
                lora_rank=8,
                reject_within_split_duplicates=True,
                group_by_document=True,
                release_sha256=file_hash(folder / "manifest.json"),
                split_sha256={s: file_hash(root / (s + ".jsonl")) for s in SPLITS},
            )
            write_json(root / "config.json", config)
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    parser.add_argument("--revision")
    parser.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "bf16"])
    a = parser.parse_args()
    recipes(a.folder, a.output, a.model, a.revision, a.precision)


if __name__ == "__main__":
    main()
