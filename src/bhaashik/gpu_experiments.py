"""Run one matched development experiment in a private workspace."""

import argparse
from importlib.metadata import version, PackageNotFoundError
import json
import os
from pathlib import Path
import platform
import tempfile
import time
from zipfile import ZipFile

from . import baselines
from .data import file_hash, write_json

PROFILES = ("colab", "kaggle", "lightning", "local")


def profile():
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ or Path("/kaggle/working").is_dir():
        return "kaggle"
    if "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ:
        return "colab"
    if (
        "LIGHTNING_CLOUD_PROJECT_ID" in os.environ
        or Path("/teamspace/studios").is_dir()
    ):
        return "lightning"
    return "local"


def unpack(bundle, dest):
    expected = {"manifest.json"} | {
        s + "-hin_Deva/dev-pending.jsonl" for s in baselines.SOURCES
    }
    with ZipFile(bundle) as archive:
        if (
            sorted(archive.namelist()) != sorted(expected)
            or sum(i.file_size for i in archive.infolist()) > 128 * 1024**2
        ):
            raise ValueError("Expected a small dev-only PyAlign archive")
        for name in sorted(expected):
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(name))
    return dest


def runtime(model, allow_cpu):
    info = dict(python=platform.python_version(), device="cpu", packages={})
    for dep in (
        "torch",
        "transformers",
        "IndicTransToolkit",
        "sacrebleu",
        "sentencepiece",
        "numpy",
        "tokenizers",
        "huggingface-hub",
    ):
        try:
            info["packages"][dep] = version(dep)
        except PackageNotFoundError:
            pass
    if model:
        import torch

        if torch.cuda.is_available():
            info.update(device=torch.cuda.get_device_name(), cuda=torch.version.cuda)
        elif not allow_cpu:
            raise RuntimeError(
                "CUDA unavailable. Select a GPU runtime or explicitly allow CPU smoke testing."
            )
    return info


def experiment(
    root, output, *, host=None, allow_cpu=False, nllb=None, indic=None, **options
):
    if output.exists():
        raise FileExistsError(output)
    if nllb and indic:
        raise ValueError("Use separate output directories for each checkpoint")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "results"
        data = unpack(root, Path(tmp) / "dev") if root.is_file() else root
        info = runtime(nllb or indic, allow_cpu)
        info.update(
            profile=host or profile(), detected=profile(), format="bhaashik.gpu-run/1"
        )
        start = time.monotonic()
        report = baselines.run(data, stage, nllb=nllb, indic=indic, **options)
        info.update(
            seconds=time.monotonic() - start,
            report_sha256=file_hash(stage / "report.json"),
        )
        write_json(stage / "runtime.json", info)
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--host", choices=PROFILES)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--nllb", type=Path)
    parser.add_argument("--indic", type=Path)
    parser.add_argument("--allow-code", action="store_true")
    parser.add_argument("--proxy", choices=["mai_Deva"])
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=128)
    print(json.dumps(experiment(**vars(parser.parse_args()))["routes"], indent=2))


if __name__ == "__main__":
    main()
