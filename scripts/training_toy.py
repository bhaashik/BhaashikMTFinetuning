"""Run the same training lessons from a Linux terminal without a notebook server."""

import argparse
from pathlib import Path

from build_training_toys import build


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="""Examples
  python scripts/training_toy.py full --root ~/private --pause
  python scripts/training_toy.py full --resume ~/private/toy-full-EXAMPLE
  python scripts/training_toy.py lora --root ~/private --gpu

Use your own trusted run path and the original device. No real corpus is needed.""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("lesson", choices=["full", "lora"])
    location = parser.add_mutually_exclusive_group(required=True)
    location.add_argument(
        "--root", type=Path, help="Existing private parent outside Git"
    )
    location.add_argument("--resume", type=Path, help="Trusted paused lesson folder")
    parser.add_argument(
        "--pause", action="store_true", help="Exit after one saved epoch"
    )
    parser.add_argument("--gpu", action="store_true", help="Require CUDA (default CPU)")
    args = parser.parse_args()
    if args.resume and args.pause:
        parser.error("Use --pause on the initial run only.")
    name, notebook = build(args.lesson == "lora")
    scope = {
        "_toy_gpu": args.gpu,
        "_toy_root": str(args.root or ""),
        "_toy_restore": str(args.resume or ""),
    }
    for cell in notebook["cells"]:
        text = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            continue
        phase = cell["metadata"]["tags"][0]
        if phase == "resume" and args.pause:
            print(
                "Paused. Save the entire folder and resume with --resume", scope["run"]
            )
            return
        if phase == "train" and args.resume:
            continue
        exec(compile(text, name, "exec"), scope)  # noqa: S102 - bundled lesson cells


if __name__ == "__main__":
    main()
