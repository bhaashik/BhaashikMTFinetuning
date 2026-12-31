# BMM translation research at Phase 5.6

## Lightning automation

Start with the [CPU-to-GPU quickstart](scripts/lightning/README.md). It includes regression testing, persistent path restoration, private backups at both pauses and final worksheet import. Use one toolkit for all three repositories. Preserve the original run directory and store reviewed exports separately. Keep hosted wake, CUDA, charges and G05 pending until independently verified.

Local quickstart rehearsal with synthetic fixtures and preconfigured CPU dependencies passed 810 regression tests with 24 conditional skips. All four toy notebooks ran. After a process restart, full and LoRA training recovered from step 6 and reached 72. Chromium verified worksheet import and export across all three projects. The GPU preflight correctly blocked without CUDA. These checks leave the hosted campaign open.

Use the same lab and run ID on CPU and GPU. Only pass `--confirm-wake` after a real stop and wake on the corresponding machine.

Import `private/automation/<run>/results.json` into the [Lightning worksheet](docs/lightning-checklist-interactive.html). Keep lab files, logs, checkpoints and browser exports outside Git. The runner checks synthetic examples. Paid resource controls, private R1 authorization, hosted validation and final integration decisions remain manual.

The local CPU rehearsal passed all four toy notebooks and both training modes reached step 72. The dashboard, synthetic rating export, two-pass LaTeX build and worksheet JSON round trip passed. The GPU preflight recorded BLOCKED without CUDA and retained CPU evidence. A process restart does not test Studio storage or billing. Run `python3.12 scripts/lightning/selftest.py` for the eight offline toolkit checks.

C03 permits this toolkit and the listed documentation updates. Keep executable copies synchronized. Check the exact proposed diff with D01 before merging.

## D01 rerun and Lightning testing

[Lightning AI checklist](docs/lightning-checklist.md) · [Interactive Lightning worksheet](docs/lightning-checklist-interactive.html)

PyAlign `6a301b9`, EmbedAlign `a99cd8b` and MT `7b1fb60` passed D01. The
remote revisions matched, the whitespace checks were clean and the simulated
merges had no conflicts. The local record now has 14 passes, eight blocked
checks and no failures. This is a review of the listed baselines.

Review CPU lessons, imports and reporting. Require C12–C13 for Studio recovery, G02–G04 for GPU training and authorized G05 evidence for R1.

Use the blank 16-check worksheet for a separate hosted run. Record the actual
commit IDs in C03. Verify CPU recovery before allocating a GPU and confirm
shutdown in G06. Keep worksheet exports, evidence and private data outside
Git. Refresh D01 and D02 on the proposed integration before merging.

## Manual testing before merge

Use the [22-step checklist](docs/manual-testing.md) or download the [offline worksheet](docs/manual-testing-interactive.html). Start a new record for each set of three commit IDs. Check the approval import in C08, CPU lessons and reports in C11–C14, and GPU restart in G04. Track authorized R1 inference separately in G05.

Record failures and skipped work explicitly. Complete D01–D02 for each repository before recommending a merge. Hosted checks remain pending until a tester records evidence. Keep exported JSON, logs, credentials and private artifacts outside all checkouts. The blank checklist is shared across all three repositories. Keep the Markdown and HTML copies synchronized.

Use `refactor/parallel-data` for this checkout. Verify with `git branch --show-current` before running setup or refreshing an existing clone. Keep private inputs, outputs and checkpoints outside Git.

Before considering a merge to main, record the tested commit, host, device, commands, results and any failures. Review the diff and select only changes that passed manual testing.

[Lightning terminal guide](docs/lightning-terminal.md) covers CPU and GPU machines, cost comparisons, installation, training, checkpoint recovery and shutdown.

[Prepare publication tables and figures](docs/publication.md) · [Troubleshooting](docs/troubleshooting.md)

[Phase 5.6 GPU quickstarts](docs/phase56-quickstart.md) · [Full setup and review instructions](docs/phase56-colab-kaggle.md)

The standalone GPU workflow is ready for a baseline run. Pretrained results
are still pending. Keep the three refactor branches separate from main.

| Component | Branch | Recovery revision | Responsibility |
|---|---|---|---|
| BhaashikPyAlign | refactor/reconcile-pyalign | f13ae8d | Review, adjudication, batching, private development export |
| BhaashikEmbedAlign | refactor/corpus-alignment | d3ed4e6 | Document tracing, direction evidence and cross-host checks |
| BhaashikMTFinetuning | refactor/parallel-data | 40aae57 | Split protection, inference, paired evaluation |

## Refactor verification

The CPU run passed 204 MT tests with 33 warnings. Five additional
checkout tests passed separately in tests/test_notebook_branch.py.
Run `python -m pytest -q` for both sets. The site and extracted training
package passed smoke checks, including the toy dashboard and publication
files. Full training and LoRA each produced identical final CPU weights
with and without a step 6 restart. These checks used synthetic training
data. They do not establish translation quality or hosted GPU performance.

## Manual checks before merging

Use a fresh private Studio and the [terminal walkthrough](docs/lightning-terminal.md).
Start on CPU. Run [Toy03](notebooks/Toy03-Training.ipynb) and
[Toy04](notebooks/Toy04-LoRA.ipynb) with new output folders. Pause at step 6,
stop the machine, reopen the same workspace and resume to step 72. Check
that evaluation includes both test rows and the dashboard opens. On a GPU,
verify CUDA, repeat LoRA, record peak memory and credits, then confirm the
machine stops. No paid Studio or GPU validation has been recorded here.
Keep Phase 5.6 inference separate and use approved development inputs only.

## CPU training and restart rehearsal

Toy03 and Toy04 bundle the trainer, checkpoint storage, data, language and
evaluation modules. Regenerate with `python scripts/build_training_toys.py`
after changing these sources. The terminal runner uses the same cells.
The first full-state checkpoint is step 6. Resume to 72 and inspect
development loss and generated hypotheses. The tiny model can repeat
words or give empty output. No quality claim follows from this exercise.
The Transformers 4.46 RNG restore path now permits NumPy uint32 state
during that specific load. Keep the original package versions and only
use trusted checkpoints. Phase 5.6 remains inference-only.

## Notebook publication steps

Phase 5.6 step 12 and Toy02 step 6 embed the writer from b2d203b.
Use the [notebook instructions](docs/publication.md#from-a-notebook).
The trial and analysis archives remain separate. Do not mix synthetic
and real results. When changing publication.py, synchronize the embedded
module in both Phase 5.6 variants and Toy02. Run the paired GPU fixture,
toy notebook, standalone notebook and publication tests.

Verification included all 153 launcher previews and the private R1
integrity check. The publication ZIPs from Toy02 and both Phase 5.6
variants compiled with two passes of pdflatex using synthetic results.
Checks covered optional reviewer statistics, changed inputs, synthetic
labels and the four permitted report files. The GPU host fixtures simulate
provider behavior and cannot verify real model quality or GPU capacity.

## Writing from completed analyses

Install the publication extra or rebuild the portable evaluation ZIP.
The launcher now has 153 actions. Use
`python scripts/ui/launch.py publication --guide` with the verified
step 10 analysis.json and a new private output folder. Add --agreement
for the matching step 11 statistics or --toy for invented practice.
Keep both PNGs with summary.md and summary.tex. The generator intentionally
omits source text, predictions, reviewer names, input filenames and row IDs.
Record model revisions and experimental details from the original trial.
Never infer research conclusions from toy scores or source-copy overlap.

The earlier publication suite passed 202 tests with 33 warnings. Portable execution and
two-pass LaTeX compilation were exercised with invented paired outputs.
Separate checks covered a simulated three-route experiment and the private
R1 copy control. No pretrained GPU result has been established.

## CPU practice and Studio setup

Start with [Toy01](notebooks/Toy01-Translation.ipynb) and
[Toy02](notebooks/Toy02-ErrorReview.ipynb). The examples use four invented
English to Hindi pairs and need no credentials. Run
`python -m pytest -q tests/test_toy_notebooks.py` to check the embedded
toolkit, missing translations, numeric error and reviewer disagreement.
Keep executed notebooks, model outputs and filled dashboards outside Git.
See the [CPU and GPU setup](docs/phase56-quickstart.md) and
[Lightning guide](docs/lightning-setup.md). Machine eligibility and rates
depend on the account. The T4 suggestion awaits hardware validation.
A CPU review after step 8 cannot replace the pinned snapshot checks in
the original session.

## Notebook integration handoff

Both standalone notebooks embed the analysis code and dashboard from
1fd1e15 alongside the existing inference runner. Keep the matching
cohort, original input and model snapshots available. Step 2 rejects Git
work directories before creating trial folders. Step 8 retains the original
archive format. Run 9 and 10 before stopping compute to create the separate
private review ZIP. Step 11 accepts reviewer JSON for that dashboard.
Use a private Lightning Studio only after checking team access, CUDA,
credits, hourly cost and shutdown. No particular account tier is assumed.

The eight host/cohort simulations use synthetic translations, mocked CUDA
and simulated Colab downloads. Separate CPU checks used the verified R1
bundle and source-copy control on all four simulated profiles. A Chromium
test loaded the generated Lightning-profile dashboard in memory, exported
and resumed two synthetic reviewers, and ran step 11. Live provider
entitlements, pretrained inference, GPU memory and human judgments still
need verification. Keep model results separate from fixture metrics.

## Current state and next action

Start with [the terminal menu](scripts/ui/README.md). Run
`python scripts/ui/launch.py --list` from this checkout. The master
generates independent launchers from the catalog with `--export NEW_DIR`.
The companion repositories provide the alignment, review and audit code.

The original six input files were recovered privately. Repeating the trace
gave 15,684 unique same-line matches, 3,349 ambiguous pairs and 48 missing
pairs. The historical frozen queues, review selections and plan were
unavailable. [R1](docs/phase56-r1.md) is a new development-only cohort.
The standalone notebook, offline verifier and replay script share its
expected archive digest. Store source files, traces and the replay plan in
private storage independent of any execution environment.

The next experiment is a matched pair of pretrained GPU runs on R1.
Collect the complete private result archive and checkpoint revisions
before repeating on another host. No pretrained GPU results are claimed.
If the old manifests reappear, check overlap by document and normalized
text before using historical data. Quarantine all other records meanwhile.

## Historical data boundary

Start with the [repair report](docs/BMM-CORPUS-REPAIR.md) and
[release procedure](docs/data.md#reproducible-reviewed-releases).
The six source files contain 19,081 pairs. Check that Git LFS has
materialized the original document files before tracing either side.
Retain ambiguous matches and line offsets for review. Never automatically
swap or approve a row based on a direction score.

The historical plan reserved the original calibration and validation
examples, matching texts and candidate documents. The replacement queues
did not retire those reservations. A seed and the row counts alone cannot
reproduce the plan. Recover the original reservation records and frozen
manifest before rebuilding the queues. Keep test references isolated.

All 4,480 training, 567 development and 542 test candidates were pending
review. The 39 context-based suggestions and 107 repeated groups need
separate adjudication. Keep structural editing opt-in. Preserve reviewer
decisions and provenance separately from automated suggestions.

## Resume development inference

1. Verify the private R1 bundle with
   `python scripts/ui/launch.py verify-r1 /private/bmm-dev-r1.zip`.
   Use the [R1 notebook](notebooks/Phase56-R1.ipynb). For a historical
   replay only, pair the original Phase56.ipynb with its original bundle.
2. Follow the [four-host guide](docs/phase56-colab-kaggle.md). Pin both
   model revisions from the reference run. Use four beams, batch size four
   and a 128-token limit across hosts. Keep tokens out of saved notebooks.
3. Compare NLLB-200 distilled 600M with IndicTrans2 Indic-to-Indic distilled
   320M. Only Maithili has a native route in both. Label Bhojpuri and
   Magahi IndicTrans2 results as Maithili proxy runs.
4. Follow the [paired protocol](docs/bmm-experiments.md#phase-56-paired-gpu-evaluation)
   to match IDs and revisions, then report BLEU and chrF++ with paired
   document bootstrap intervals (1,000 draws, seed 42). Check paired.json
   and run the evaluator separately if absent. Inspect translation errors
   and prediction differences across hosts before interpreting deltas.

The historical development sets span 13 Bhojpuri, 7 Maithili and 4 Magahi
documents. Report that limited coverage alongside uncertainty. Source-copy
scores in the repair report measure overlap only. Review reference quality,
baseline evidence and split integrity before starting fine-tuning.

Keep corpora, manifests containing examples, review projects, predictions
and runtime archives in private storage outside Git. Archive checksums
and model revisions with each trial.

## Verification including the CPU lessons

| Suite | Passed | Skipped |
|---|---:|---:|
| PyAlign Python, including file exchange | 126 | 0 |
| PyAlign JavaScript | 21 | 0 |
| EmbedAlign Python | 454 | 24 |
| MT Python, including both standalone notebooks, CPU lessons and publication | 202 | 0 |

The 24 skips are host-specific notebook checks. The MT run emitted 33
deprecation warnings from datasets and Transformers. CPU verification used
Python 3.12, PyTorch 2.6.0, Transformers 4.46.3, NumPy 1.26.4 and
PyArrow 18.1.0. PyArrow 27 rejected that NumPy version. Use writable
cache directories when the default home is read-only.

Run `PYTHONPATH=src python -m pytest -q` with the train and dev extras.
Build with `python scripts/build_site.py`, then run
`PYTHONPATH=src python scripts/check_site.py` with Playwright and Chromium.
See the sibling handoffs at PyAlign 2b1d04c and EmbedAlign e1c3c02 for their
commands. These revisions add documentation to the recovery bases above.

All 147 launcher previews passed. The extracted standalone verifier checked
the ZIP and unpacked files. The private replay matched the frozen ZIP byte
for byte. Chromium checked site navigation, configuration download, report
handling and mobile layout. Simulated host tests and tiny CPU training
fixtures do not establish pretrained quality or GPU availability.

## Offline error review

Use the [analysis guide](docs/analysis.md) for the five evaluation actions
added after the R1 handoff. The catalog now has 152 actions. Generate a
private dashboard from the extracted prediction folders and give each
reviewer an independent copy. Preserve the analysis JSON with exported
judgments. Report findings by language and processing route. Automatic
signals are provisional. The R1 source-copy dashboard exercises the tooling
without supplying any pretrained or human quality estimates.

### Earlier offline evaluation verification

The MT suite passed 186 tests with 33 warnings, including upstream deprecations. The portable package isolation regression passed separately after collection. PyAlign passed 126 Python and 21 JavaScript tests. EmbedAlign passed 454 tests and skipped 24 conditional notebook checks.

All 152 launcher previews passed. The built wheel contained the matching dashboard template. Browser checks covered the portable and site versions and all 567 R1 copy-control rows. The rebuilt private R1 dashboard and analysis JSON matched the earlier artifacts byte for byte by SHA-256. These checks cover reproducibility and UI behavior. Pretrained model quality, GPU execution and human judgments remain unverified.
