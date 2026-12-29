#!/usr/bin/env python3
"""Search the Bhaashik workflows, launch a task, or export standalone scripts."""

import argparse
import difflib
import subprocess
import sys
from pathlib import Path

import task

HERE = Path(__file__).resolve().parent


def export(actions, destination):
    source = (HERE / "task.py").read_text(encoding="utf8")
    destination.mkdir(parents=True, exist_ok=False)
    for key, action in actions.items():
        script = destination / ("run_" + key + ".py")
        code = source.replace("ACTION = None", "ACTION = " + repr(action), 1)
        compile(code, str(script), "exec")
        script.write_text(code, encoding="utf8")
        script.chmod(0o755)
    print(f"Created {len(actions)} independent scripts in {destination}")


def run(key, args):
    standalone = HERE / "tasks" / ("run_" + key + ".py")
    command = (
        [str(standalone)] if standalone.is_file() else [str(HERE / "task.py"), key]
    )
    return subprocess.call([sys.executable, *command, *args])


def matches(actions, text):
    words = text.casefold().split()
    if words and words[0] in task.REPOS:
        project = words.pop(0)
        actions = {key: a for key, a in actions.items() if a[1] == project}
    return [
        a
        for a in actions.values()
        if all(
            w in " ".join((a[0], a[1], a[4], task.REPOS[a[1]])).casefold()
            for w in words
        )
    ]


def show(items):
    for i, (key, project, _, _, title, _) in enumerate(items, 1):
        print(f"{i:3}  {project:5} {key:22}  {title}")


def menu(actions):
    print("\nBhaashik  /  Research tools\n")
    if len(actions) <= 10:
        show(list(actions.values()))
        print("Type a task name or * to choose by number.")
    else:
        print("PyAlign (py)     Prepare data, align files, review and adjudicate")
        print("EmbedAlign       Trace, repair, train embeddings and audit predictions")
        print("MT (mt)          Verify R1, train models and evaluate translations")
        print("Try prepare, review, verify-r1, gpu, dashboard or compare-runs.\n")
        print(
            "Filter by project (py, embed, mt), workflow (review, gpu, train), or type * for all."
        )
    print("Choose a name directly, or search and enter a number. Q exits.")
    while True:
        query = input("\nFind a workflow > ").strip()
        if query.lower() in ("q", "quit"):
            return 0
        if not query:
            continue
        items = matches(actions, "" if query == "*" else query)
        if query in actions:
            key = query
        elif items:
            show(items)
            choice = input("Number or name (Enter goes back) > ").strip()
            if choice in actions:
                key = choice
            elif (
                choice.isdecimal()
                and len(choice) < 6
                and 1 <= int(choice) <= len(items)
            ):
                key = items[int(choice) - 1][0]
            else:
                if choice:
                    print("Enter a listed number or task name.")
                continue
        else:
            print("No matches. Try one word such as review, prepare, GPU or notebook.")
            continue
        while True:
            print(
                f"\n{key}  /  {actions[key][4]}\nExample arguments  {actions[key][3] or '(none)'}"
            )
            mode = (
                input("[G]uide  [H]elp  [O]ptions  [D]octor  [P]review  [B]ack > ")
                .lower()
                .strip()
            )
            if mode in ("b", ""):
                break
            flags = {
                "g": "--guide",
                "h": "--help",
                "o": "--native-help",
                "d": "--doctor",
                "p": "--dry-run",
            }
            if mode not in flags:
                print("Choose G, H, O, D, P or B.")
                continue
            try:
                status = run(key, [flags[mode]])
                if status:
                    print(
                        f"Task exited with status {status}. Check the hint above or choose O for options."
                    )
            except KeyboardInterrupt:
                print("\nStopped. Check for partial outputs before restarting.")


def main():
    actions = task.catalog()
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples
  python launch.py                         Start the interactive menu
  python launch.py --list review           Search by name or purpose
  python launch.py prepare --guide         Edit example inputs one at a time
  python launch.py review --port 8765      Start the local review editor
  python launch.py gpu --dry-run           Preview the copy control
  python launch.py gpu --native-help       See all model and GPU flags
  python launch.py paired --help           Read the task example and hints
  python launch.py --export my-tools       Create standalone scripts in a NEW folder

Use -- before backend flags that have the same name as launcher flags.
The current directory is the working directory. Do not put private outputs in Git.""",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--list",
        nargs="?",
        const="",
        metavar="SEARCH",
        help="show all tasks or filter the catalog",
    )
    group.add_argument(
        "--export",
        type=Path,
        metavar="NEW_FOLDER",
        help="write one self-contained Python file per task",
    )
    parser.add_argument("name", nargs="?", help="task name from --list")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="task arguments")
    if "prepare" not in actions:
        parser.epilog = """Examples
  python launch.py --list
  python launch.py dashboard --guide
  python launch.py compare-runs --help
  python launch.py review-stats --native-help"""
    options = parser.parse_args()
    if options.name and (options.export or options.list is not None):
        parser.error("Quote a multiword filter or give a single export path.")
    if options.export:
        export(actions, options.export)
        return 0
    if options.list is not None:
        items = matches(actions, options.list)
        if not items:
            parser.error("No matches. Try --list without a filter.")
        show(items)
        return 0
    if not options.name:
        if not sys.stdin.isatty():
            parser.print_help()
            return 0
        return menu(actions)
    if options.name not in actions:
        nearby = difflib.get_close_matches(options.name, actions, n=3)
        parser.error("Unknown task. Try " + (", ".join(nearby) or "--list"))
    # argparse strips a literal separator before REMAINDER. Preserve backend flags.
    return run(options.name, sys.argv[2:])


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.", file=sys.stderr)
        sys.exit(130)
    except (OSError, ValueError) as exc:
        print(
            f"Error — {exc}\nCheck actions.txt, directory permissions and use a new export folder.",
            file=sys.stderr,
        )
        sys.exit(2)
