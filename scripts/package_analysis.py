"""Build the portable toolkit without reading any research input."""

import argparse
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "scripts/ui"
MODULES = (
    "__init__.py",
    "data.py",
    "evaluation.py",
    "analysis.py",
    "analysis.html",
    "publication.py",
)


def build(path):
    actions = [
        s
        for s in (UI / "actions.txt").read_text(encoding="utf8").splitlines()
        if "|bhaashik.analysis " in s or "|bhaashik.publication|" in s
    ]
    with ZipFile(path, "x", ZIP_DEFLATED) as package:
        package.writestr("actions.txt", "\n".join(actions) + "\n")
        package.writestr(
            "requirements.txt", "sacrebleu==2.4.3\nnumpy>=1.26,<3\nmatplotlib>=3.7,<4\n"
        )
        package.write(ROOT / "LICENSE", "LICENSE")
        package.write(ROOT / "docs/analysis.md", "README.md")
        writing = (ROOT / "docs/publication.md").read_text(encoding="utf8")
        package.writestr(
            "publication.md", writing.replace("](analysis.md#", "](README.md#")
        )
        help_text = (ROOT / "docs/troubleshooting.md").read_text(encoding="utf8")
        for guide in ("phase56-quickstart.md", "lightning-setup.md", "phase56-r1.md"):
            help_text = help_text.replace(
                "](" + guide,
                "](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/"
                + guide,
            )
        package.writestr("troubleshooting.md", help_text)
        for name in ("launch.py", "task.py"):
            package.write(UI / name, name)
        for name in MODULES:
            package.write(
                ROOT / "src/bhaashik" / name,
                "BhaashikMTFinetuning/src/bhaashik/" + name,
            )
        for line in actions:
            key, _, target, example, *_ = line.split("|")
            module, *args = target.split()
            body = io.BytesIO()
            with ZipFile(body, "w", ZIP_DEFLATED) as app:
                for name in MODULES:
                    app.write(ROOT / "src/bhaashik" / name, "bhaashik/" + name)
                app.write(ROOT / "LICENSE", "LICENSE")
                app.writestr(
                    "__main__.py",
                    f"""import sys
try:
    from {module} import main
except ImportError as exc:
    sys.exit(f"{{exc}}. Install sacrebleu==2.4.3 and numpy>=1.26 in this Python environment.")
if len(sys.argv)==1:
    print("Example  python {key}.pyz {example}")
    sys.argv.append("--help")
sys.argv[1:1] = {args!r}
main()
""",
                )
            package.writestr(key + ".pyz", body.getvalue())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New ZIP filename")
    build(parser.parse_args().output)
