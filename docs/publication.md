# Prepare results for manual publication writing

This CPU workflow produces an evidence summary for a researcher to check.
It does not write a paper, establish data rights or validate model origin.
Start with a trusted analysis.json from Phase 5.6 step 10, the dashboard
command or Toy02. Keep the original predictions and revisions separately.

## From a notebook

**Toy02, step 6** runs on CPU. Run the example in order to include the
two simulated reviewers. To try only automated metrics, run steps 1–3
and then 6 in a fresh kernel. The report always carries a synthetic label.

**Phase 5.6 and Phase 5.6 R1, step 12** use the verified step 10 result
from the same trial and session. Run after step 10 for model scores alone,
or after step 11 for scores and reviewer statistics. Rerunning step 10
clears the earlier review selection. If you change the mode, revisions
or trial, repeat the appropriate validation and analysis steps. Preserve
the original input and both earlier ZIPs. A publication ZIP cannot
reconstruct the underlying trial.

The notebooks stage the project generator automatically and install
Matplotlib during setup. Plotting uses CPU. For a completed session,
use the portable method below with your saved analysis.json. There is
no need to reallocate a GPU just to format results.

Save the printed SHA-256 and download the new ZIP before disconnecting.
Phase 5.6 downloads it automatically in Colab. Toy02 uses the step 4
download switch. On another host use the printed path. Each run writes
a fresh folder. Extract all four files together. The ZIP excludes raw
data, model weights, analysis JSON, reviewer exports and plot caches.

## From the repository

Use Python 3.10–3.13 from the MT checkout. Install the plotting extra once.

```bash
python -m pip install -e ".[publication]"
python scripts/ui/launch.py publication --guide
python scripts/ui/launch.py publication /private/run/analysis.json /private/notes
```

The command also runs as `python -m bhaashik.publication`. Use a new output
folder outside Git on every attempt. With reviewer statistics, supply
the agreement.json produced from the exact same dashboard in step 11.

```bash
python -m bhaashik.publication /private/run/analysis.json /private/reviewed --agreement /private/run/agreement.json
```

## From the portable evaluation ZIP

Extract the toolkit into its own directory. Extract the worked Toy02
examples into another folder. From the toolkit directory run

```bash
python -m pip install -r requirements.txt
python publication.pyz /private/toy/analysis.json /private/practice --agreement /private/toy/agreement.json --toy
```

Replace the sample paths. Use --toy for invented results and simulated ratings.
For a real trial omit --toy. For a single system the same command shows
score intervals. With a matched baseline it shows paired differences.
A step 8 trial ZIP must first go through [run-folder scoring](analysis.md#phase-56-runs).
Keep the raw archive private. No GPU or online service is needed after setup.

## Read the four outputs

| File | Purpose |
|---|---|
| summary.md | Markdown tables and relative figure links |
| summary.tex | Standalone LaTeX source with matching tables and figures |
| scores.png | Route-level corpus scores, with separate candidate and baseline bars |
| signals.png | Percentages of empty, copied and number-changed predictions |

Keep the four files together. Open the Markdown in a viewer that supports
tables. To make a PDF install a TeX distribution with pdflatex, geometry,
booktabs, graphicx and longtable. From inside the output directory run twice
so column widths settle.

```bash
pdflatex -no-shell-escape -halt-on-error summary.tex
pdflatex -no-shell-escape -halt-on-error summary.tex
```

## Before drafting

1. Confirm the analysis fingerprint and archive digest. The checksum
   detects edits. It cannot authenticate authorship. Retrieve repository
   revisions, hardware, model IDs, checkpoint hashes and decoding details
   from the original trial records. File-mode labels are deliberately generic.
2. State the cohort, language direction, row and document counts, pending
   status and any proxy processing. R1 is reconstructed development data.
   Its historical overlap is unknown. Never describe it as held-out test
   evidence. Source-copy results describe overlap.
3. Describe BLEU, chrF++ and TER with their printed SacreBLEU settings.
   Differences are candidate minus baseline before rounding. Lower TER
   is preferable. The paired higher/tied/lower counts use sentence chrF++.
   Intervals use the 2.5th and 97.5th percentiles of bootstrap draws.
   A small sample or a short toy run does not support significance claims.
4. Separate automated signals from human judgments. An issue can trigger
   multiple signals. Compare coverage, reader overlap and agreement.
   Kappa can be undefined when expected agreement is one. Avoid treating
   selected reviews as an unbiased estimate over the corpus.
5. Review the source documents, language coverage, permissions and disclosure
   risks before sharing even aggregate results. Small counts can be sensitive.
   The summary omits sentences, row IDs, paths, names and free-text comments.
   Keep source JSON, reviewer exports and all generated reports outside Git.

See [troubleshooting](troubleshooting.md) for failed runs.
