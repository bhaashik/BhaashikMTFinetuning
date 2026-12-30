#!/usr/bin/env python3
"""Terminal form and direct runner. Export embeds one action per standalone file."""

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ACTION = None
REPOS = {
    "py": "BhaashikPyAlign",
    "embed": "BhaashikEmbedAlign",
    "mt": "BhaashikMTFinetuning",
}
HERE = Path(__file__).resolve().parent


def catalog():
    data = {}
    for line in (HERE / "actions.txt").read_text(encoding="utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        key, project, target, example, title, hint = line.split("|")
        if key in data or project not in REPOS:
            raise ValueError(f"Check duplicate name or project for {key}")
        data[key] = key, project, target, example, title, hint
    return data


def locate(project):
    repo = REPOS[project]
    prefix = "BHAASHIK_" + project.upper()
    override = os.environ.get(prefix + "_ROOT")
    if override:
        root = Path(override).expanduser().resolve()
    else:
        candidates = [HERE, *HERE.parents, Path.cwd(), *Path.cwd().parents]
        root = next(
            (base / repo for base in candidates if (base / repo / "src").is_dir()), None
        )
        if (
            root is None
            and project == "mt"
            and (HERE.parent.parent / "src/bhaashik/cli.py").exists()
        ):
            root = HERE.parent.parent
    python = os.environ.get(prefix + "_PYTHON", sys.executable)
    return root, python, prefix


def hint(message, action):
    key, project, _, _, _, advice = action
    _, python, prefix = locate(project)
    lower = message.lower()
    print(f"\nHint for {key} — {advice}", file=sys.stderr)
    if "no module named" in lower or "importerror" in lower:
        print(
            f"Check {prefix}_PYTHON ({python}). Install the required extras in that environment "
            f"from the {REPOS[project]} checkout with python -m pip install -e .",
            file=sys.stderr,
        )
    if "address already in use" in lower:
        print("Choose an unused port, for example --port 8877.", file=sys.stderr)
    if "no such file" in lower:
        print(
            f"Check spelling, quotes, and paths relative to {Path.cwd()}. Use absolute paths for external files.",
            file=sys.stderr,
        )
    if "exists" in lower or "permission denied" in lower:
        print(
            "Choose a new writable destination. Preserve earlier runs.", file=sys.stderr
        )
    if "cuda" in lower or "out of memory" in lower:
        print(
            "Check CUDA-enabled PyTorch and GPU availability. For smaller batches start a new matched trial.",
            file=sys.stderr,
        )
    if any(s in lower for s in ("checksum", "mismatch", "leakage", "overlap")):
        print(
            "Check the frozen manifest, model revisions and input hashes. Do not bypass integrity checks.",
            file=sys.stderr,
        )
    print(
        "Use --help for examples or --native-help for the backend's exact options.",
        file=sys.stderr,
    )


def verify_r1(path):
    """Check the immutable archive or each extracted member before evaluation."""
    expected = {
        "bho_Deva-hin_Deva/dev-pending.jsonl": "e71c22656021af6a0f1beb19534b2eeca7682d0cda758eb2e38fe86244e12ecb",
        "mag_Deva-hin_Deva/dev-pending.jsonl": "1b6c090b1455d6dd72c31f2aa4a711b01b643bbe78ada7b8723daae47638a02b",
        "mai_Deva-hin_Deva/dev-pending.jsonl": "8dad0c7a2a4f246c5be3af9ed362700e77c8bf1b87c32334be7221f1ec56c2f7",
        "manifest.json": "22a59cab350edfb73a986c848c8155b3fe570f46aa06b096ff75af89eecdaa01",
    }
    if path.is_file():
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != "929ebc826f2251b22e38ace87270f3e1435349d8a799da01264050b8c6cc7441"
        ):
            raise ValueError("R1 archive checksum mismatch.")
        with zipfile.ZipFile(path) as bundle:
            files = {name: bundle.read(name) for name in expected}
    elif path.is_dir():
        files = {name: (path / name).read_bytes() for name in expected}
    else:
        raise ValueError(f"No such file or directory — {path}")
    for name, data in files.items():
        if hashlib.sha256(data).hexdigest() != expected[name]:
            raise ValueError(f"R1 checksum mismatch in {name}")
    for name, data in files.items():
        if name.endswith(".jsonl"):
            rows = [json.loads(line) for line in data.splitlines()]
            print(
                name.split("/")[0],
                len(rows),
                "rows,",
                len({r["document_id"] for r in rows}),
                "documents",
            )
    print(
        "R1 verified. Pending development data only. Historical split overlap is unknown."
    )
    return 0


FIELDS = {
    "publication": ("Analysis JSON", "New private summary directory"),
    "analyze": ("Predictions JSONL", "New private analysis JSON"),
    "dashboard": ("Predictions JSONL", "New private report folder"),
    "compare-runs": ("Candidate run folder", "New private report folder"),
    "visualize": ("Analysis JSON", "New private HTML"),
    "review-stats": (
        "Analysis JSON",
        "New agreement JSON",
        "First review",
        "Second review",
    ),
    "prepare": ("Source file", "New preparation directory"),
    "propose": ("Proposals JSONL", "New candidate JSONL"),
    "start-review": ("Candidates JSONL", "New project JSON"),
    "finalize": ("Saved project JSON", "New export directory"),
    "trace": ("Documents JSONL", "Pairs JSONL", "New trace JSONL"),
    "adjudicate": ("Sample", "First review", "Second review", "New agreement"),
    "batches": ("Frozen plan", "New queue directory", "Source JSONL"),
    "dev-bundle": ("Queue directory", "New ZIP"),
    "gpu": ("Development ZIP or folder", "New trial folder"),
    "baseline": ("Queues or recipes", "New result directory"),
    "paired": ("NLLB folder", "IndicTrans2 folder", "New report JSON"),
    "verify-r1": ("R1 ZIP or extracted folder",),
}


def guide(key, example):
    print(
        "Enter one value per line, without surrounding quotes. Enter keeps the example."
    )
    print("Use :back to cancel. For other options choose custom arguments.")
    mode = input("[F]ields / [C]ustom / [B]ack > ").strip().lower()
    if mode in ("b", ":back"):
        return None
    if mode == "c":
        line = input("Arguments only (quote paths with spaces) > ")
        return shlex.split(line) if line.strip() and line != ":back" else None
    if mode not in ("", "f"):
        raise ValueError("Choose F, C or B.")
    args = []
    label = ""
    labels = iter(FIELDS.get(key, ()))
    for value in shlex.split(example):
        if value.startswith("-"):
            label = value
            args.append(value)
            continue
        field = label or next(
            labels,
            "Notebook" if key.startswith("nb-") else "Argument " + str(len(args) + 1),
        )
        answer = input(f"{field} [{value}] > ")
        if answer == ":back":
            return None
        args.append(answer or value)
        label = ""
    extra = input("Additional flags (optional) > ")
    if extra == ":back":
        return None
    return args + shlex.split(extra)


def invoke(action, argv):
    key, project, target, example, title, advice = action
    root, python, prefix = locate(project)
    name = f"python {Path(__file__).name}" + ("" if ACTION else " " + key)
    usage = f"""{title}
Usage
  {name} --guide                 Edit the sample and confirm a preview
  {name} --dry-run [ARGS]        Print a command without executing it
  {name} --native-help           Show all options from {target}
  {name} --doctor                Show interpreter and checkout
  {name} [--] ARGS               Run directly with your own arguments
Example
  {name} {example or "--"}
Inputs and outputs resolve from {Path.cwd()}. Quote paths containing spaces.
Use a fresh output location. Keep private corpora and predictions out of Git.
{advice}
Set {prefix}_ROOT to the {REPOS[project]} checkout and
{prefix}_PYTHON to its Python executable if automatic detection fails."""
    if argv in (["--help"], ["-h"]):
        print(usage)
        return 0
    if argv == ["--doctor"]:
        if target == "verify-r1":
            print("Offline verification uses only the Python standard library.")
            return 0
        print(
            f"{REPOS[project]}  {root or 'not found'}\nPython  {python}\nWorking directory  {Path.cwd()}"
        )
        if not shutil.which(python) or not root or not (root / "src").is_dir():
            raise ValueError(
                f"Set {prefix}_ROOT and {prefix}_PYTHON to existing paths."
            )
        return 0
    dry = argv[:1] == ["--dry-run"]
    native = argv == ["--native-help"]
    interactive = not argv or argv == ["--guide"]
    if interactive:
        print(usage)
        if not sys.stdin.isatty() and not argv:
            return 2
        argv = guide(key, example)
        if argv is None:
            return 0
    elif dry:
        argv = argv[1:] or shlex.split(example)
    elif native:
        argv = ["--help"]
    if argv[:1] == ["--"]:
        argv = argv[1:]
    if target == "verify-r1":
        if native:
            print(usage)
            return 0
        if len(argv) != 1:
            raise ValueError("Supply exactly one ZIP or extracted folder.")
        if dry or interactive:
            print(f"Verify R1 at {argv[0]}")
            if dry or input("Run now? [y/N] ").strip().lower() not in ("y", "yes"):
                return 0
        return verify_r1(Path(argv[0]).expanduser())
    if not shutil.which(python):
        raise ValueError(f"Set {prefix}_PYTHON to a Python executable, not a folder.")
    env = os.environ.copy()
    if root:
        if not (root / "src").is_dir():
            raise ValueError(f"Correct {prefix}_ROOT. No src directory under {root}.")
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(root / "src"), env.get("PYTHONPATH")])
        )
    if target == "notebook" or target.startswith("scripts/"):
        if not root and (
            target != "notebook"
            or (not native and not (argv and Path(argv[0]).expanduser().is_file()))
        ):
            raise ValueError(f"Set {prefix}_ROOT to the {REPOS[project]} checkout.")
        if target == "notebook":
            if native:
                cmd = [python, "-m", "jupyter", "notebook", "--help"]
            else:
                if not argv:
                    raise ValueError("Specify a notebook path or use --guide.")
                path = Path(argv[0]).expanduser()
                if not path.is_absolute() and not path.is_file():
                    path = root / "notebooks" / path
                if not path.is_file() or path.suffix != ".ipynb":
                    raise ValueError(
                        f"Notebook missing at {path}. Check the refactor branch or pass an absolute path."
                    )
                cmd = [
                    python,
                    "-m",
                    "jupyter",
                    "notebook",
                    str(path.resolve()),
                    *argv[1:],
                ]
        else:
            if not (root / target).is_file():
                raise ValueError(
                    f"Missing {target}. Verify {prefix}_ROOT and the branch."
                )
            if key == "check-site" and argv:
                if native:
                    print(
                        usage,
                        "\nThis check takes no arguments. Run with -- after building the site.",
                    )
                    return 0
                raise ValueError("check-site takes no arguments. Use -- to run.")
            cmd = [python, str(root / target), *argv]
    else:
        cmd = [python, "-m", *target.split(), *argv]
    if dry or interactive:
        if root:
            print("Source   " + str(root / "src"))
        print("Command  " + shlex.join(cmd))
        if dry or input("Run now? [y/N] ").strip().lower() not in ("y", "yes"):
            return 0
    # Inherit stdin and stdout for interactive annotation, progress and JSON pipes.
    errors = ""
    with subprocess.Popen(cmd, env=env, stderr=subprocess.PIPE) as child:
        try:
            while True:
                part = child.stderr.read1(4096)
                if not part:
                    break
                text = part.decode(errors="replace")
                sys.stderr.write(text)
                sys.stderr.flush()
                errors = (errors + text)[-8192:]
            code = child.wait()
        except KeyboardInterrupt:
            child.terminate()
            raise
    if code:
        hint(errors, action)
    return code if code >= 0 else 128 - code


def main(argv):
    action = ACTION
    try:
        if not action:
            actions = catalog()
            if not argv or argv[0] not in actions:
                print(
                    "Choose a task with python launch.py --list, then use python task.py NAME --help.",
                    file=sys.stderr,
                )
                return 2
            action = actions[argv.pop(0)]
        return invoke(action, argv)
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.", file=sys.stderr)
        return 130
    except (ValueError, OSError) as exc:
        print(f"Error — {exc}", file=sys.stderr)
        if action:
            hint(str(exc), action)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
