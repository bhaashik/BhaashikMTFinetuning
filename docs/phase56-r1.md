# Phase 5.6 R1 development reconstruction

R1 matches the historical counts. Lost review decisions and calibration,
validation and test membership cannot be inferred from those counts.
Use this cohort for provisional inference only. Keep every other row
quarantined, including unused rows from the selected documents. Before
training or test reporting, obtain independent review and a verified
split plan. Do not reuse pilot resources for final evaluation.

| Source to Hindi | Rows | Documents | Copy BLEU | Copy chrF++ |
|---|---:|---:|---:|---:|
| Bhojpuri | 228 | 13 | 13.51 | 42.73 |
| Maithili | 285 | 7 | 11.02 | 44.11 |
| Magahi | 54 | 4 | 13.74 | 43.62 |

The source-copy control measures overlap with pending references. Selection
did not use scores. These figures are separate from the historical control.

## Reproduce privately

Use Python 3.12 with the three sibling refactor checkouts. The original
document index comes from EmbedAlign d3ed4e6 and the exporter from PyAlign
f13ae8d. Materialize the EmbedAlign plain-text files with Git LFS first.
Keep the six original UTF-8 files in their original language folders
under an extracted root outside Git. Run from the MT repository.

```sh
python scripts/rebuild_r1.py /private/bmm-human-sen-aligned-corpus /private/replay
python scripts/ui/launch.py verify-r1 /private/replay/bmm-dev-r1.zip
python scripts/ui/launch.py gpu /private/replay/bmm-dev-r1.zip /private/control --host local --limit 128
```

For non-sibling checkouts pass --embed and --pyalign with their repository
roots. The output must be new. It contains private trace files, plan,
queues and bundle. Retain the full directory privately. Only the verified
development ZIP goes to a GPU host. Follow the [four-host guide](phase56-colab-kaggle.md).

Expected SHA-256 for the original R1 ZIP

```
929ebc826f2251b22e38ace87270f3e1435349d8a799da01264050b8c6cc7441
```

A mismatch stops the replay. Check source versions, filenames, original
bytes, line endings and compression environment. Do not replace the
expected hash to force acceptance. Use a separate version for changes.

## Selection procedure

1. Trace both sides to the original document lines. Retain only unique
   listed-order same-line matches. Preserve raw text and generate new IDs
   from language and one-based archive line numbers.
2. Recreate 100 ten-line omission blocks per language with seed 42.
   Exclude their candidate documents and matching texts on either side.
3. Group traced documents globally by shared text after NFC normalization,
   case folding and whitespace collapse. Use only single-document groups.
   Exclude identical sides and repeated text.
4. Shuffle sorted eligible documents with seed 42. Minimize surplus rows
   at each fixed document count by dynamic programming. Preserve one row
   per document before randomly trimming 0 Bhojpuri, 51 Maithili and
   2 Magahi rows. Retain diagnostic flags without automatic approval.
5. Hash the input records and queue files, export through PyAlign and
   require the frozen ZIP digest. Exact matching cannot exclude paraphrases
   or recover historical exposure.

## Review actual translations in Colab

Use steps 9–12 of Phase56-R1.ipynb after saving the original trial ZIP.
Step 10 reads the current trial directly. It rechecks checkpoint files,
prediction hashes, development inputs and settings. Keep the snapshots
available. For NLLB alone skip step 7 and set MODE to 'nllb'. The default
paired mode requires the approved IndicTrans2 run. Keep every ZIP private.

Extract the second ZIP and open index.html offline. Follow the
[review guide](analysis.md) for filters, annotations and agreement.
Use the matching analysis.json with step 11. Dashboard flags need human
verification. Report pending references, proxy routes and small document
counts alongside scores. Do not pool R1 with historical runs.

Run [step 12](publication.md#from-a-notebook) for a third archive containing
summary.md, summary.tex, scores.png and signals.png. Check its digest before
releasing the runtime. Keep the step 8 and 10 archives for reproducibility.
If you already closed the session, run the portable publication command
on the saved analysis.json with optional matching agreement.json.
