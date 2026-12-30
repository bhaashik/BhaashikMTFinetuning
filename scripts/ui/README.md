# Bhaashik task menu

Use Python 3.12 for the menu. Open a terminal in the extracted folder and run

```sh
python launch.py
```

In the MT source checkout use `python scripts/ui/launch.py` instead. Commands
below assume you are in the launcher folder. You can also call launch.py by
absolute path from a private working directory. Relative data paths use
your current directory. Some older evaluation scripts use repository-specific
paths. Check their options and configuration before starting.

## Find a task

Type a task name such as `prepare`, a filter such as `mt gpu`, or `*`.
Pick a number. G edits fields, H explains the task, O shows the backend's
full options, D checks paths, P previews a command, and B returns to search.
Press Enter to keep an example value. Type paths with spaces directly into
individual fields. Use quotes around such paths in custom argument mode.
Choose C for a full replacement argument list, including when removing flags.
Enter :back to cancel. Only Y runs a guided preview. Q exits the search prompt.
Direct commands with arguments start immediately. The menu never evaluates
shell commands. It forwards arguments as separate values.

```sh
python launch.py --list
python launch.py --list "embed lexicon"
python launch.py --list nb-
python launch.py prepare --guide
python launch.py gpu --help
python launch.py gpu --native-help
python launch.py gpu --dry-run "private data/bmm-dev-r1.zip" trial-01
python launch.py prepare --doctor
```

The bundled master calls tasks/run_NAME.py. Any one of these files may be
copied out and run independently with the same arguments. The master in a
source checkout uses task.py and actions.txt until you export the scripts.
To create another set, use a new directory.

```sh
python launch.py --export my-tools
python my-tools/run_prepare.py --help
python my-tools/run_verify-r1.py /private/bmm-dev-r1.zip
```

Use `--` to forward launcher-reserved flags verbatim or to run a command
that takes no arguments. A preview checks command construction only.
The launcher preserves backend exit codes and sends hints to standard error.

## Choose project environments

The menu, help, export and R1 verifier use the Python standard library.
The other scripts call the original implementations. Install each project
in its own virtual environment. Use its optional extras for neural models,
training, repairs or browser checks. For example, on Linux or macOS adjust
these paths to point to your own local checkouts.

```sh
export BHAASHIK_PY_ROOT=/projects/BhaashikPyAlign
export BHAASHIK_EMBED_ROOT=/projects/BhaashikEmbedAlign
export BHAASHIK_MT_ROOT=/projects/BhaashikMTFinetuning
export BHAASHIK_PY_PYTHON="$BHAASHIK_PY_ROOT/.venv/bin/python"
export BHAASHIK_EMBED_PYTHON="$BHAASHIK_EMBED_ROOT/.venv/bin/python"
export BHAASHIK_MT_PYTHON="$BHAASHIK_MT_ROOT/.venv/bin/python"
python3.12 -m venv "$BHAASHIK_PY_ROOT/.venv"
"$BHAASHIK_PY_PYTHON" -m pip install -e "$BHAASHIK_PY_ROOT"
```

Repeat the environment creation and editable installation for the other
two projects. On Windows PowerShell use assignments such as
`$env:BHAASHIK_MT_ROOT = 'D:\projects\BhaashikMTFinetuning'` and select
the corresponding `.venv\Scripts\python.exe`. The menu also searches
for sibling checkouts by repository name. Without an interpreter override,
it uses the Python that started the menu. Doctor checks paths only.

| Key | Repository branch | Typical requirements |
|---|---|---|
| py | BhaashikPyAlign · refactor/reconcile-pyalign | Python 3.12+, Node 24 for review conversion |
| embed | BhaashikEmbedAlign · refactor/corpus-alignment | Base dependencies and task-specific extras |
| mt | BhaashikMTFinetuning · refactor/parallel-data | Python 3.10–3.13, train or repairs extras as needed |

Notebook actions open Jupyter Notebook in the selected environment.
They do not execute cells. Install notebook there and open a private working
copy by absolute path. For hosted GPU services, upload the notebook yourself
to an authorized host. The R1 notebook is supplied separately from the
historical Phase56 notebook. The launchers contain no corpus or checkpoints.

## Walk through a review

Use a new directory for each run. Keep filenames with spaces quoted.
Inspect the flags before accepting any decisions.

```sh
python launch.py prepare bho.txt prepared --corpus pilot --kind paired --target hin.txt --source-lang bho_Deva --target-lang hin_Deva
python launch.py propose prepared/proposals.jsonl candidate.jsonl --method preserve --check-direction
python launch.py start-review candidate.jsonl project.json
python launch.py review --port 8765
```

Open the printed loopback address, load project.json, review the pairs
and export checked.json. Stop the server with Ctrl+C. Then run

```sh
python launch.py finalize checked.json exported
python launch.py import-review exported --strict-languages bho_Deva hin_Deva --holdout dev.jsonl --holdout test.jsonl --output approved.jsonl
```

Supply real, independent holdouts. Use trace, cohorts, adjudicate, calibrate,
plan, batches, recover and release as appropriate. Keep unreviewed proposals
and human decisions separate. Run audit before training. The menu leaves
structural editing and automatic approval at their project defaults.

## Phase 5.6 R1

```sh
python launch.py verify-r1 bmm-dev-r1.zip
python launch.py gpu bmm-dev-r1.zip trial-01/copy --host local --batch-size 4 --beams 4 --limit 128
python launch.py nb-mt-phase56-r1 /private/Phase56-R1.ipynb
python launch.py paired trial-01/nllb trial-01/indictrans2 paired.json --samples 1000 --seed 42
python launch.py platform-audit nllb colab/nllb kaggle/nllb
```

The first two commands verify input and run a source-copy control. The
notebook handles the actual GPU experiments. Run paired and platform-audit
only after extracting matching results. Pin both revisions and use identical
decoding settings. IndicTrans2 uses a Maithili proxy for Bhojpuri and Magahi.
R1 is pending development data with unknown historical overlap. Never use
it for training, calibration or final test reporting. The generic gpu action
also accepts other cohorts, so verify R1 explicitly before running it.

## If something fails

* Missing module — run the task with --doctor. Check the selected Python,
  branch, source path and optional extras. For the review converter run
  node --version. Jupyter must be installed in the selected environment.
* Missing data — check absolute paths, capitalization, and Git LFS files.
  A three-line LFS pointer is not the corpus. Keep private data outside Git.
* Output already exists — inspect the partial run and choose a new path.
* Checksum or cohort mismatch — recover the corresponding manifest and
  inputs. Do not disable integrity checks or mix old and R1 results.
* GPU memory failure — reduce the batch size in a new trial on each host.
  Model access failures require checking checkpoint permissions. Never put
  tokens in command arguments, saved notebooks or reports.
* Browser editor unavailable — check the printed port on the machine running
  the server. The editor binds to loopback. Keep it private.

## Private recovery

The catalog has 153 actions, including 60 notebook launchers. To regenerate
R1 from the original six files, read the [replay protocol](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/phase56-r1.md)
and run `python launch.py rebuild-r1 --native-help`. A new directory is
required. The script regenerates traces, applies benchmark and duplicate
exclusions, exports only pending development rows and checks the frozen
archive digest. Keep all generated files outside source control.

## Evaluation and error review

Run `python launch.py --list dashboard` for guided scoring, comparison and
visualization. The [evaluation guide](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/analysis.md)
covers analyze, dashboard, compare-runs, visualize, review-stats and publication. Keep the
HTML, analysis JSON and every reviewer export private. These files contain
sentences or judgments. Only use predictions from matched cohorts.

Run `python launch.py publication --guide` with a checked analysis.json.
Install the publication extra in the MT environment. Optional arguments
include `--agreement agreement.json` and `--toy`. See the
[writing guide](../../docs/publication.md) and [troubleshooting](../../docs/troubleshooting.md).
