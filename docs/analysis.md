# Bhaashik translation evaluation and error review

Use Python 3.10–3.13. No model, token, web service or GPU is required.
The portable ZIP contains the menu and six independent Python archives.
Extract it into a fresh directory. From there, run

```sh
python -m pip install -r requirements.txt
python launch.py
```

Choose dashboard, compare-runs, analyze, visualize, review-stats or publication. Use G
for guided fields and P to preview a command. From a full MT checkout,
install the project with `python -m pip install -e ".[publication]"` and use
`python scripts/ui/launch.py` instead. Each portable .pyz can also run
independently with the listed dependencies installed. In the examples below,
replace `python dashboard.pyz` with `python launch.py dashboard` for the
menu's direct command form. The other five names work the same way.

## Build a portable copy

From the root of the MT checkout, run

```sh
python scripts/package_analysis.py /private/Bhaashik-Evaluation.zip
```

Choose a new ZIP filename in an existing directory. The builder includes
only the analysis modules, dashboard template, six commands, launcher,
license, guide and dependency list. It needs no predictions. Keep generated
analysis JSON, filled dashboards and review exports separate from this ZIP.
To check installation, extract into a fresh folder and run
`python launch.py --list` and `python dashboard.pyz --help`.

## Start with predictions

For each translation, supply one UTF-8 JSON object per line with a unique
string id, source, target (reference) and prediction. Use an empty string
for a missing prediction. Provide document_id for every row. Domain and
paired source_lang and target_lang tags are optional. Example synthetic row

```json
{"id":"ex1","document_id":"example","source_lang":"eng_Latn","target_lang":"hin_Deva","source":"The bus leaves at six.","target":"बस छह बजे जाती है।","prediction":"बस सात बजे जाती है।"}
```

```sh
python dashboard.pyz candidate.jsonl reports --baseline baseline.jsonl
python analyze.pyz candidate.jsonl scores.json --samples 1000 --seed 42
python visualize.pyz scores.json review.html
```

Omit --baseline for a single system. To compare two systems, match source,
reference, ID, language, domain and document exactly. Order can differ.
File mode uses the supplied metadata and cannot verify model provenance.
Output must be new and outside any Git checkout. HTML and analysis JSON
include original sentences and references. Use a private directory, avoid
public hosting and never commit generated files.

## Phase 5.6 runs

Extract the trial ZIP privately. Each system directory should contain a
report.json and route folders with their prediction files. A development
input ZIP alone contains no model outputs. For example

```sh
python dashboard.pyz trial/copy copy-review --system copy
python compare-runs.pyz trial/indictrans2 comparison --system indictrans2 --baseline trial/nllb --baseline-system nllb
```

The comparison uses the first system as candidate. The loader checks run
report hashes when runtime metadata is present, prediction checksums, route
labels, counts, input hashes, cohort and decoding settings. Source-copy
controls must reproduce the source. Preserve the trial revisions separately.
For official GPU comparison also run the repository's paired action, which
requires CUDA metadata and checkpoint records. Hashes detect changes but
cannot establish origin. Keep the native Maithili direction distinct from
Maithili proxy processing for Magahi and Bhojpuri. R1 has pending references
and unknown historical overlap. Keep it for development only.

## Inspect differences

Open index.html locally in a trusted browser. All charts and review controls
are embedded. The route selector changes the population for the charts.
Click a bar to filter the inspection list. Reset filters restores the route.
A search matches IDs, documents and sentence text. A paired signal bar selects
rows flagged by either system. The signal dropdown filters the candidate.
Change sorting to inspect regressions, improvements or original order.
Deleted reference words are struck through and candidate additions underlined.

* BLEU uses case-sensitive 13a tokenization. chrF++ uses word bigrams.
  Higher scores are better. TER measures edit effort and lower is better.
  Exact match normalizes NFC and whitespace. Word differences use minimum
  whitespace-token edit distance without TER shifts. They can reflect
  legitimate translation alternatives.
* The bootstrap uses SacreBLEU 2.4.3 additive statistics and identical
  resamples for paired scores. It reports percentile 95% intervals for
  BLEU and chrF++ or their candidate-minus-baseline differences. Sampling
  units are whole documents, with sentence fallback only when no IDs exist.
  One unit gives no interval. Few documents give unstable estimates. A
  sentence-level chrF++ gain is descriptive and is not a significance test.
* Slice scores are corpus chrF++ recomputed per domain, source length,
  document and provenance group. Provenance can be unavailable. Do not
  average slice scores to reconstruct corpus scores.
* Automated signals include copying, duplicate outputs, missing output,
  unusual length, numeric changes against the source or reference, script
  mix, punctuation changes, Hindi negation cues, repeated phrases, model
  markers, encoding artifacts and zero word overlap. Digit runs normalize
  decimal characters across scripts. Word-form numbers, inflection, dialect
  differences, spelling variants and paraphrases can produce false positives
  or missed errors. Shared Devanagari does not identify the language.

## Record and compare human judgments

1. Choose each route and rate the candidate for adequacy and fluency from
   1 to 5. Use 1 for unusable, 3 for partial and 5 for fully adequate or
   fluent. Intermediate scores indicate intermediate quality.
2. Add zero or more issues with a category, severity and optional exact span.
   Use Minor for a local defect without material loss, Major for a changed
   or omitted meaning and Critical for a consequential error. Select the
   source or reference for omissions. Record reference and alignment defects
   separately. Suggested corrections never change a prediction or training row.
3. Save each judgment, enter a pseudonymous reviewer code and export the JSON
   before closing. Check the download. Use Resume JSON on the same dashboard.
   A resume replaces in-memory judgments. This tool stores no browser history
   of ratings. Export frequently. To keep reviews independent, each reviewer
   starts with a clean copy of the same report.
4. Use the matching analysis.json to summarize one or more exports.

```sh
python review-stats.pyz comparison/analysis.json agreement.json reviewerA.json reviewerB.json
```

Counts in the human chart are reviewed rows per label. In agreement.json,
category and severity counts are issue occurrences. signal_review counts
reviewed flagged rows and rows with any issue. It does not measure the
precision of a particular linguistic diagnosis. Pairwise raw agreement
and unweighted Cohen's kappa use shared IDs only, separately for each route,
rating, worst severity and observed category presence. Null means undefined.
Adjudication IDs identify discrepancies in ratings or category/severity
lists. Notes, corrections and spans still require manual comparison.

Inspecting flagged rows alone biases estimates of error prevalence. Use a
separate random sample or full independent review for quality estimates.
The dashboard displays system identity. Use PyAlign's blind preference
workflow for a blinded comparison. Contextual meaning, hallucination,
idiomaticity, social register, dialect and reference validity require
qualified bilingual reviewers.

## Publication notes

Run `python publication.pyz analysis.json /private/notes` for Markdown
and LaTeX tables plus two PNG figures. Add `--agreement agreement.json`
for matched reviewer statistics and `--toy` for invented examples.
Keep the four generated files together. See the
[writing guide](publication.md) and [troubleshooting](troubleshooting.md).

## Troubleshooting

Use --help on any archive. For checksum errors, recover the original
artifacts and check that both runs used the same split. For a missing
module, install requirements in the same interpreter that starts the menu.
If the browser disables scripts on local files, use a trusted local browser
that allows self-contained HTML. Never upload private reports to an online
HTML viewer. The Python analysis file remains usable without a browser.
