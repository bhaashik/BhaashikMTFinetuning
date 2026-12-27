# Data contract and provenance

See the [BMM corpus repair report](BMM-CORPUS-REPAIR.md) for historical cleaning, alignment experiments and the human validation procedure.

> **Project scope** — [BhaashikMTFinetuning](https://github.com/bhaashik/BhaashikMTFinetuning/tree/refactor/parallel-data#project-scope) validates and splits sentence pairs for MT experiments.
> If using the [PyAlign reviewer](https://github.com/bhaashik/BhaashikPyAlign/blob/refactor/reconcile-pyalign/docs/REVIEW.md), import the approved MT JSONL.
> Keep review project JSON for editing and A3 for word alignment.
> Human approval still requires a separate check for leakage across splits.

## Repeated sentence pairs and leakage rules

It is normal for a corpus to contain the same source–target pair multiple
times. Such pairs **inside the same split** are permitted by default, and
their counts are recorded by the audit. Set
`reject_within_split_duplicates=True` only for strict corpus cleaning.
When working in notebooks, set
`"reject_within_split_duplicates": True` in the first settings cell.

The exact source–target pair (or the same normalized source alone) must
**never cross the train, development and test partitions**. Document IDs are also checked by default; `group_by_document=False` permits document boundaries to cross splits but never permits source/pair leakage. Cross-split
leakage checks run even when optional `validate_data=False`. The splitter
also verifies that the combined split records form an exact one-to-one
partition of the original corpus, keeping originally repeated pairs in one
split while preserving their distinct row IDs. The splitter does not
silently deduplicate data or discard rows.

> **Current usage:** configure `data_mode` in the notebook's
> first `EXPERIMENT` cell: `aligned_text` (two files),
> `tsv` (one tab-separated file), `jsonl`, `pre_split`, or
> `example`. The shared workflow handles conversion and seeded splitting;
> old snippets below remain valid as direct Python-library calls.
> See [the experiment guide](experiment-guide.md).

Each UTF-8 JSONL row is one parallel sentence:

```json
{"id":"corpus-doc17-003","source":"...","target":"...","source_lang":"bra_Deva","target_lang":"hin_Deva","document_id":"corpus-doc17","domain":"news","provenance":"corpus@revision","license":"SPDX-or-license-URL"}
```

Required: nonempty string `id`, `source`, `target`. For multilingual or extended-language work also supply **both** `source_lang` and `target_lang` on each JSONL row (e.g. `bra_Deva` and `hin_Deva`). The pair must be complete; incomplete or invalid tags are rejected. Legacy single-direction corpora may omit both and use explicit notebook defaults. Predictions add `prediction` (empty outputs are retained and scored). Domain/document IDs are optional for loading, but research releases should include them, along with provenance and license. Files may contain multiple language directions if **each row is explicitly tagged**. Reverse by swapping source/target, swapping both language fields, and documenting that operation. The original text stays unchanged; model-specific prefixes are added during tokenization. See [multilingual adaptation](multilingual-adaptation.md). Language tags belong in config, not sentence text. Never conflate Magahi with Hindi or Bhojpuri.

## Conversion from two aligned plain-text files

If your source and translation are stored in **two** UTF-8 files, one sentence
per physical line, select `CONVERT_ALIGNED_TEXT=True` in any of the three
model notebooks. Point the variables at your actual input files (including
Kaggle-attached datasets in `/kaggle/input/...`). The converter preserves
both original files and creates one tagged JSONL for seeded splitting.

```python
from bhaashik.text_conversion import convert_aligned_text_files

result = convert_aligned_text_files(
    "/kaggle/input/your-dataset/bho.txt",
    "/kaggle/input/your-dataset/hin.txt",
    "/kaggle/working/BhaashikMTFinetuning/data/local/bho-hin/parallel.jsonl",
    source_lang="bho_Deva", target_lang="hin_Deva",
)
print(result["sentence_pairs"])
```

Strict checks **always run**, including when `VALIDATE_DATA=False`:
both inputs must exist, the number of physical lines must match, every line
must contain a nonempty sentence in **both files**, and language tags must
be syntactically valid. It does not silently skip blank lines or guess which
sentences belong together. Line numbers produce stable IDs, and optional
`domain`, `provenance` and `license` metadata are accepted.
SHA-256 input/output hashes and settings are recorded in
`parallel.jsonl.manifest.json`; unchanged outputs are reused, while changed
inputs or corrupt output trigger an error. The converter cannot confirm that
line-paired sentences are correct translations, or infer document boundaries.

The new JSONL then goes through `split_parallel_jsonl` with your chosen
`SPLIT_SEED` and ratios. Keep the **same split and manifest for all models**.
Full corpus diagnostics remain optional for initial smoke tests but should
be enabled before real research training.

## Optional single-file splitting

A language pair may arrive as **one** UTF-8 `parallel.jsonl` instead of
pre-split train/dev/test files. Use the shared function:

```python
from bhaashik.data_splitting import split_parallel_jsonl

manifest = split_parallel_jsonl(
    "data/local/bra-hin/parallel.jsonl",
    "data/local/bra-hin/splits-s42-80-10-10",
    seed=42, ratios=(0.80, 0.10, 0.10),
    source_lang="bra_Deva", target_lang="hin_Deva",
    group_by_document=True, validate=False,
)
print(manifest["counts"], manifest["actual_ratios"])
```

The function writes `train.jsonl`, `dev.jsonl`, `test.jsonl` and
`split_manifest.json` into a **new** output directory. It does not modify
the input; identical runs reuse manifest-verified outputs, and changed
options/data require a distinct output directory. Seed controls the initial
shuffle; changing it generally changes assignments. Grouping keeps any
`document_id` together and also keeps repeated normalized source texts
together, even when documents are distinct. A document/source group is
indivisible, so actual ratios can differ. At least three independent groups
are required. `group_by_document=False` is available only when document-level
independence is not required; identical sources are still grouped.

The `source_lang`/`target_lang` parameters are optional **defaults for an
entire single-direction file**. If rows are already tagged individually with
mixed directions, omit both defaults so their labels are retained. The
splitter does not introduce artificial text prefixes or change gold target
strings.

`validate=False` skips the full `audit` on creation and is meant for
initial mechanics testing, **not research approval**. Schema validity and
nonempty splits are always enforced. Change to `validate=True` for the exact
ID, source, pair and document leakage audit; notebook
`VALIDATE_DATA=True` additionally computes corpus diagnostics and plots.
Model trainers independently enforce train/dev audits during actual training.
Near-duplicates, shared paraphrases and related content can still leak across
groups, so inspect the corpus manually and freeze split hashes for research.
The test split must not influence model selection.

Store private/local data under ignored `data/local/`. The tiny examples are original illustrative fixtures, not a benchmark or a claim of native-speaker gold quality. Have language experts validate all real data.

## Candidate sources (verify terms and coverage before download)

- [FLORES-200](https://github.com/facebookresearch/flores): held-out evaluation for NLLB languages; retain dev/devtest separation. Existing models may have benchmark exposure. Never add these test sentences to finetuning.
- [BPCC / IN22](https://github.com/AI4Bharat/IndicTrans2): training and evaluation resources for scheduled languages including Maithili; do not assume Bhojpuri/Magahi coverage or one license for all components.
- [OPUS](https://opus.nlpl.eu/): inspect actual language pair availability, domain, deduplication and each constituent corpus's license. A catalog listing is not a quality guarantee.
- Community-contributed, consented text: document speaker region, variety, orthographic choices, rights and annotation process.

Acquisition is deliberate and manual in v0.1: the toolkit does not silently download, redistribute or synthesize datasets. Keep a manifest of URLs, versions, hashes, licenses, filtering counts and split membership. Preserve raw text separately; use NFC/whitespace normalization for leak detection, not Hindi spelling replacement. Add near-duplicate and semantic-overlap review to the implemented exact checks. Audit IDs, source texts, parallel pairs and document overlap across all splits before training. Freeze test hashes in the paper's artifact release.

## Import a Phase 1 review

For the full preparation and review sequence see
[PyAlign parallel data](https://github.com/bhaashik/BhaashikPyAlign/blob/refactor/reconcile-pyalign/docs/PARALLEL.md).
After PyAlign finalizes a v2 review, verify the local release before use.

```sh
bhaashik-review-import release
bhaashik-review-import release --output parallel.jsonl
```

From a checkout use `PYTHONPATH=src python -m bhaashik.review_import`.
The importer requires only the standard library. It verifies file checksums,
row counts, proposal and revision records, decisions, segment metadata and
the actual approved texts. A stale export, duplicate ID or empty approved
dataset fails validation. Output uses a new file and never replaces an
existing one. Without `--output` the command only reports results.

Keep the release manifest and original preparation files with the experiment.
Checksums detect file changes and do not authenticate a reviewer. Review
automatic approvals and provenance before use. The intake audit runs on a
single corpus. Run the document-aware split and cross-partition audit
separately before training. Existing plain MT JSONL workflows are unchanged.

### Reviewing corpus warnings

The review import report includes `approved_proposal_warnings` for approved
rows originating from direction, gap or duplicate-document warnings, and
`duplicate_documents` for matching ordered documents in approved data.
Check these groups before splitting a dataset. Warnings preserve provenance
even when reviewers have corrected a proposal. They do not remove examples,
reverse language direction or bypass the existing validation rules.

### Strict reviewed training intake

```sh
bhaashik-review-import exported --strict-languages bho_Deva hin_Deva --holdout dev.jsonl --holdout test.jsonl --output train.jsonl
```

Strict intake requires exact language tags, distinct bilingual text and
named manual approval transitions for both translation and sentence alignment.
Reviewer identities are self-reported. Anonymous and automatic approvals
do not qualify. Make fresh explicit decisions after undo or redo if needed.
Resolve pending and flagged items and reject remaining unmatched items.
Approved examples with original direction, language, script, gap or
duplicate-document warnings block strict intake even after editing. Reprepare
corrected inputs and review them again before strict export. Strict mode
rejects repeated pairs within any supplied split.

Repeat --holdout to audit external splits for overlapping IDs, documents,
normalized sources and pairs before copying approved data. Without holdouts
only the approved file is audited. Both options are independent. Existing
commands without these options keep the original intake policy.

## Reproducible reviewed releases

Use one global run for all language directions sharing data. IDs and
original document identifiers must be stable and globally meaningful.
Before splitting, restore document IDs from source records, include the
full set of documents used for direction work or external evaluation in
the reserve file, and keep training resources independent of evaluation
data. A reserve file is parallel JSONL with document IDs. Repeat --reserve
for multiple files. Omitting it leaves no external protection.

```sh
python -m bhaashik.release preview --plan candidates.jsonl --reserve holdouts.jsonl
python -m bhaashik.release release-v1 --review bho_Deva hin_Deva bho-export --review mai_Deva hin_Deva mai-export --review mag_Deva hin_Deva mag-export --reserve holdouts.jsonl --ratios .8 .1 .1 --seed 42
```

Plan mode creates an ID manifest only. Review mode runs strict review
import on every finalized folder. It also rejects approved origins with
trace warnings. Use a new output directory for each build. The release
contains train.jsonl, dev.jsonl, test.jsonl and manifest.json. A successful
build accounts for all approved input rows as assigned or excluded.
Rejected examples remain in the review exports. Confirm that the named
decisions are genuine and that adjudication is complete before release.

The splitter connects identical normalized texts on either side, including
in opposite directions, and links by document and original review evidence.
Any connection to a reserved key excludes the entire component. At least
three unreserved groups must remain. Seeded largest-first allocation
reduces language-specific squared count deviations from the requested
ratios. Inspect actual route counts, especially with very large groups.
It cannot guarantee representation for every language in every split.
Exact text checks cannot detect all paraphrases or undisclosed model exposure.

Rebuild with identical files, input order, versions and seed. Compare
manifest hashes and output files. A review edit can change grouping and
assignments. Freeze final evaluation documents before comparing models.
The older splitter and import commands keep their existing defaults.

## Screen recovered pairs against a frozen plan

Use the Phase 3 plan, the exact original inputs in order, and every subsequent
protected queue. Repeat --base, --holdout, --extra or --input as needed.
Each --input combines raw, unsegmented parallel JSONL with unresolved
document IDs and EmbedAlign's hints from the corresponding ordered trace.
Keep the ID namespace and source revision fixed.

```sh
python -m bhaashik.recover preview/manifest.json recovery \
  --base candidates.jsonl --holdout holdouts.jsonl \
  --extra calibration.jsonl --extra validation.jsonl \
  --input bho-pairs.jsonl bho-hints.jsonl \
  --input mai-pairs.jsonl mai-hints.jsonl \
  --input mag-pairs.jsonl mag-hints.jsonl
```

The screen rebuilds the original manifest and refuses discrepancies.
It freezes development, test, every excluded row and the supplied reserves.
It checks IDs, case-folded NFC text with collapsed whitespace on either
side, and all candidate documents. Exact repeated pairs are screened in
ID order. Inspect report.json for hashes and excluded IDs. pending.jsonl
contains candidates for review only. Inputs and split assignments stay
unchanged. The screen cannot detect paraphrases or missing reserve files.

Prepare pending rows in PyAlign, run preserve with --check-direction,
and start review without automatic acceptance. Inspect original files
before confirming provenance. Strict intake blocks trace warnings.
After adjudication keep a separate verified revision, repeat leakage
checks on corrected text and document IDs, and retain the frozen dev and
test files when evaluating a training extension. Never silently re-split
a benchmark to accommodate newly recovered examples.

## Frozen MT preparation and LoRA configurations

Keep model developers away from held-out review material. Generate PyAlign
queues from the unchanged plan and its exact sources. After independent
review, pass finalized exports from every route and split in one run.
Repeat --review for each folder. The illustrative shell loop assumes the
folders below contain separately finalized exports with approved rows.

```bash
reviews=()
for src in bho_Deva mai_Deva mag_Deva; do
  for part in train dev test; do
    reviews+=(--review "$src" hin_Deva "exports/$src/$part")
  done
done
python -m bhaashik.release reviewed --frozen plan/manifest.json \
  --base-source traceable.jsonl --reserve holdouts.jsonl \
  --reserve calibration.jsonl --reserve validation.jsonl "${reviews[@]}"
python -m bhaashik.recipes reviewed jobs --model /path/to/local/nllb-checkpoint
```

Supply original reserve files first, in order. Additional protected files
follow them. For multiple sources repeat --base-source. Frozen mode
reconstructs the plan, checks original proposals against the source and
assigns approved rows according to their origins. Merges across frozen
boundaries, unplanned origins and corrected text matching another split
fail. Excluded originals remain protected. Rejected rows stay outside
the release. Retain manifests and inspect coverage after review. A newly
recovered row needs a separately audited plan extension. Frozen mode
will not silently insert it.

Recipes expect a reviewed frozen manifest and recheck the global audit,
including both sides of each pair. Each route needs all three splits.
Use a local NLLB checkpoint or supply --revision with a 40-character
commit ID for the remote model. Archive the local checkpoint separately.
Use --precision fp16 or bf16 only on compatible hardware. Generated
configurations default to fp32, seed from the plan, LoRA rank 8, three
epochs and maximum length 128. Paths are absolute. Regenerate if moving
the bundle. Train and dev checksums are checked before loading the model.
Use the untouched model on reviewed dev first, inspect token coverage and
truncation, and compare against source copying. Keep test for final scoring.
See [BMM results](BMM-CORPUS-REPAIR.md) for the scope of the smoke tests.

See [matched NLLB and IndicTrans2 development experiments](bmm-experiments.md) for checkpoint requirements, native coverage and controlled LoRA comparisons.
