# Repairing the Magahi, Maithili and Bhojpuri parallel corpora for Hindi MT

## Why the original data could not safely go straight into finetuning

A manually translated collection can lose its alignment when people edit,
convert or concatenate the two sides separately. A missing line can turn
every following example into a plausible-looking sentence paired with the
wrong translation. Reversing a pair teaches the opposite of the requested
language direction. Repeating the same document under two filenames can
put training answers into the test set. All four languages use Devanagari,
so a script check alone can pass every one of these errors.

The historical log records a concrete mismatch of 147 lines in
`10_bho.txt` and 148 in `10_hin.txt`. File suffixes varied between
`_bh`, `_bho`, `_hi`, `_hin` and WX variants. Romanized text could look
like the wrong language. Some valid long translations were discarded.
The repository pilot also found duplicated documents and possible
opposite-language passages. The uploaded files have equal counts within
each pair, yet substantial direction and duplication concerns remain.

**Release status.** This is a reconstruction of documented cleaning,
a reproducible alignment evaluation and a procedure for completing review.
There is no row-by-row human sign-off establishing that the entire archive
has been corrected. Treat these data as candidates pending adjudication.
The experiments did not overwrite the original files or approve a training set.

## 1. Which material was examined

Three bodies of evidence must be kept separate.

1. The [historical repair log](https://github.com/bhaashik/BhaashikEmbedAlign/blob/7011b12/scratch/legacy_docs/SESSION_2024-11-28_BilingualEmbeddings_CorpusRepair.md)
   describes the original PV-BMM plain-text collections and two successive
   cleaning passes. These passes predate the current integration phases.
2. The repository pilot examined individual files, including extended
   Bhojpuri material. In EmbedAlign it found 105 Devanagari Bhojpuri
   document pairs with 20,154 versus 20,157 lines and 89 Maithili document
   pairs with 9,054 lines per side. A separate PyAlign tokenized collection
   had 34,874 lines including 1,449 marker lines. These collections overlap.
3. The supplied human sentence-aligned archive contains six part-1 text
   files, one source and one Hindi file per pair. The current audit used
   UTF-8 with optional BOM and preserved line order. It measured 19,081
   pairs. Names and counts alone cannot prove that a particular historical
   script produced this revision.

## 2. Historical cleaning and recovery of valid text

The early scripts located counterparts by numeric stem and language suffix,
stripped lines, removed blanks independently and zipped the remaining
lines by position. The first filter required 5–1,000 characters and
Devanagari text. Independent blank removal can shift the sequence.
Positional zip stops at the shorter side and loses unmatched tails.

The recorded manual intervention was a review of the filtering assumptions.
The project owner identified WX transliteration as an explanation for
some script failures and questioned the exclusion of long translations.
The [revised cleaner](https://github.com/bhaashik/BhaashikEmbedAlign/blob/7011b12/scratch/legacy_code/repair_all_corpora_improved.py)
collapsed whitespace, retained the five-character minimum, removed the
upper length limit and attempted WX-to-Devanagari conversion with
indic-transliteration. Heuristics included Latin letters, underscores,
internal capitals and certain digit patterns. A Latin name or acronym can
trigger this rule by mistake. Preserve the raw form for comparison.

| Pair | Historical input | First pass | Revised pass | Supplied archive |
|---|---:|---:|---:|---:|
| Magahi–Hindi | 1,829 | 1,771 | 1,811 | 1,810 |
| Maithili–Hindi | 9,054 | 9,037 | 9,053 | 9,053 |
| Bhojpuri–Hindi | 8,228 | 8,119 | 8,218 | 8,218 |
| Total | 19,111 | 18,927 | 19,082 | 19,081 |

The revised filter retained 155 additional pairs. The log reports WX
changes on 71 source and 70 target lines for Magahi, 349 and 37 for
Maithili, and 111 and 28 for Bhojpuri. These are conversion counts.
They do not establish semantic agreement. The one-pair Magahi difference
between the log and the supplied archive remains unexplained.

A [separate historical language-ID script](https://github.com/bhaashik/BhaashikEmbedAlign/blob/7011b12/scratch/legacy_code/repair_all_corpora_with_langid.py)
contains an automatic swap when both rule-based predictions point to
the opposite languages and both confidences exceed 0.5. Its presence
does not establish which archive rows were swapped. No verified swap
ledger was available. The current workflow only flags suspected reversals.

## 3. Auditing the supplied archive before editing

For each language pair separately, normalize to Unicode NFC and collapse
whitespace for comparison. Count each exact repeated bilingual pair after
its first occurrence. Count identical source and target strings separately.
A length outlier has a longer side exceeding three times the shorter side
in normalized characters. Categories can overlap.

| Pair | Repeated pairs | Identical sides | Length outliers | Empty sides |
|---|---:|---:|---:|---:|
| Magahi–Hindi | 94 | 16 | 5 | 0 |
| Maithili–Hindi | 449 | 13 | 21 | 0 |
| Bhojpuri–Hindi | 1,110 | 19 | 439 | 0 |

A repeated greeting can be legitimate. A copied document can bias a
benchmark. The earlier repository pilot found four duplicate Bhojpuri
document groups, 150_bh/55_bho, 171_bh/175_bh, 41_bho/42_bh and
58_bho/97_bh. Keep equivalent documents in one split. Check whether
identical sides are names, conventional expressions or untranslated text.

PyAlign preserves the raw text, normalized segments, record and document
identities, offsets, paragraph boundaries and warning flags in
`bhaashik.parallel/1`. Start with preserve mode. Keep source file hashes
and the original document map. If the map is unavailable, use numbered
windows for diagnosis only. A window cannot establish document independence.

## 4. Separating direction errors from shifted alignment

EmbedAlign's markers-v1 counts distinct language markers on each side.
For each text the vote is the number of expected-language matches minus
opposite-language matches. Examples include Hindi है, Bhojpuri बा,
Maithili अछि and Magahi हइ. Shared vocabulary, short passages and names
limit the evidence. Two positive votes with a combined magnitude of at
least three support the expected direction. Two negative votes meeting
that threshold suggest reversal. Opposing signs indicate mixed evidence.
Insufficient evidence leaves a pair uncertain.

| Pair | As listed | Possible reversal | Mixed | Uncertain |
|---|---:|---:|---:|---:|
| Magahi–Hindi | 964 | 4 | 234 | 608 |
| Maithili–Hindi | 6,049 | 117 | 109 | 2,778 |
| Bhojpuri–Hindi | 1,809 | 1,340 | 905 | 4,164 |

A line may be in the opposite language and also belong to a neighbouring
line. Inspect both questions independently. In the repository pilot,
Maithili file 85_mt source line 27 appeared Hindi and closer to target
line 28. Bhojpuri 53_bho and 85_bh line 412 also required inspection.
These are review leads in the repository files. Do not apply their line
numbers to the concatenated archive.

A controlled experiment alternated original and swapped order for 500
examples per pair and checked another 500 per pair. It assumed the
original order was correct. At a 95% fitting target and ten decisive
calls minimum, Bhojpuri had no qualifying threshold. A threshold of two
gave 416 agreements in 416 decisive Maithili calls and 301 in 305 Magahi
calls on the second samples. This measures agreement with the constructed
orientation. Keep production settings unchanged until independent human
labels are available.

## 5. Recovering sentence boundaries and omissions

The legacy dynamic program remains available. The optional gap-aware
program follows a monotonic path through source and target positions.
For each cell it chooses the highest cumulative score from a 1:1 match,
1:0 or 0:1 gap, or 1:2 or 2:1 join. Backtracking preserves original
segment identities. The band follows relative document position, normally
within 24 positions, with a one-million-cell limit. Crossing matches need
separate review. Do not enable block reversals in gap-aware mode.

The local score combines 35% compact character-length ratio, 35% sentence
scorer evidence and 30% character-bigram Dice overlap. Matching numeral
sequences add 0.08 when numbers occur. A mismatch subtracts 0.22.
Clamp to [0,1], subtract 0.40 and subtract another 0.39 for a join.
A gap scores −0.26. These engineering weights discourage swallowing an
unrelated line in a join. They are not calibrated probabilities.

For example, suppose the source sequence is A, B, C and the translations
are A′, C′. A positional pairing assigns C′ to B. A successful gap path
returns A–A′, B–empty, C–C′. The reviewer must find B′ or reject the
unmatched row. Never train on a fabricated target or silently drop the gap.

## 6. Dictionaries, embeddings and controlled results

The tracked EmbedAlign lexicon.txt, lexicon_l.txt and cleaned_lex.txt
were inspected through Git LFS. They contain English–Frisian material
and zero Devanagari lines. No suitable pretrained bilingual vector files
were found in the three checkouts. They were excluded from BMM scoring.

The experiment reused the saved Phase 2 Bhojpuri dictionary and vectors
after checking regenerated values for equality. It reconstructed the two
other pilot resources from the same recipe. For each pair, exclude training
rows sharing either raw source or raw target with sampled blocks. Count
word presence once per line. Select the best target word by bilingual
Dice association 2 × joint count / (source count + target count), requiring
three joint occurrences and a score above 0.35. For vectors, assign each
remaining pair a shared 96-dimensional standard normal vector from NumPy
default_rng(42). Sum these random context vectors for each distinct word
on each side and retain words occurring at least twice. This is a small
random-indexing model. No transformer or external embedding service was used.

| Pair | Dictionary entries | Source vectors | Hindi vectors |
|---|---:|---:|---:|
| Magahi–Hindi | 949 | 1,977 | 1,956 |
| Maithili–Hindi | 3,511 | 8,214 | 6,646 |
| Bhojpuri–Hindi | 1,909 | 8,014 | 7,688 |

The assisted scorer uses whitespace tokens and NFC. For covered source
words, dictionary hits contribute 65% and length 35%. With no coverage
it uses length. The embedding scorer averages unit word vectors, normalizes
the sentence mean and blends 70% nonnegative cosine with 30% lexical
score. Missing vector evidence falls back to lexical scoring.

For each pair, Python Random(42) sampled 100 nonoverlapping complete
ten-line blocks. In each, remove one Hindi line at zero-based index 1–8.
Count recovery only when the exact orphan appears alone against an empty
target. Also count all proposed source-only gaps and exact surviving
one-to-one matches with positions adjusted for the deletion.

| Scoring | Magahi /100 | Maithili /100 | Bhojpuri /100 | Exact gaps / proposed | Surviving pairs /2,700 |
|---|---:|---:|---:|---:|---:|
| Gap-aware baseline | 99 | 98 | 66 | 263/325 | 2,423 |
| Dictionary | 99 | 100 | 68 | 267/328 | 2,421 |
| Vectors | 99 | 99 | 68 | 266/327 | 2,423 |
| Combined | 99 | 100 | 68 | 267/327 | 2,424 |

The earlier default DP recovered 62 of 300 induced omissions. All four
gap-aware settings preserved 2,676 of 3,000 original positions on intact
blocks. The combined method improved recovery by four and surviving
agreement by one over the gap-aware baseline. In Bhojpuri it recovered
68 of 100 omissions but proposed 126 gaps. Repeated passages, document
overlap and pre-existing misalignment limit these estimates. No automatic
acceptance threshold follows from this experiment.

## 7. Manual checking, evidence and remaining work

The historical record supports a human-origin corpus and human feedback
on the filters. The pilot identified suspicious passages and duplicate
documents. Browser tests exercised edits, decisions, saves, reloads and
exports using simulated judgments. A consistency test compared the
browser and Python profiles on 300 simulated labels. These checks establish
software behaviour. They provide no human-verified estimate of direction,
word links or translation quality. The original annotators, adjudication
decisions, number of corrected rows and reasons for individual changes
cannot be reconstructed from the six final text files alone.

Two local review queues now contain 100 examples per pair each. They use
different ten-line windows outside the omission benchmark and share no
IDs, window IDs or NFC whitespace-normalized sentences. They exclude
identical sides and are intended for direction work. Window boundaries
are artificial and do not rule out shared underlying documents. They
are unlabeled. Obtain the original document map before a release split.

### Procedure for bilingual reviewers

1. Open **Calibrate direction** in the [graphical reviewer](https://github.com/bhaashik/BhaashikPyAlign/blob/refactor/reconcile-pyalign/docs/REVIEW.md)
   before inspecting predictions. Label the sides as listed, reversed,
   mixed or unsure. Save partial work with Export labels. Have a second
   reviewer independently check ambiguous cases and record disagreements.
2. Fit the profile on the calibration queue alone. Label a separate
   validation queue blind. Report sample size, fraction receiving a
   decisive call, agreement among those calls, missed reversals and false
   reversals for each pair. A profile with zero calls has no measurable
   precision. Do not relax thresholds just to increase coverage.
3. In normal verification mode inspect original and working text. Compare
   at least the previous and next sentences on both sides. Check names,
   numbers, predicates, negation and omitted clauses. For a suspected
   inversion, first decide whether the same two sentences translate one
   another. If they do, correct the source assignment in a traceable
   new preparation revision. Preserve the original IDs and reason.
4. For a shift, locate reliable anchors before and after it. Enable text
   editing only for actual textual errors. Enable structural editing only
   when segments or links must change. Join or split within the anchored
   span, account for every segment and recheck affected word links.
   An absent translation stays unmatched until supplied or rejected.
5. Record reviewer names, reasons and separate translation and sentence
   decisions. For a word-alignment benchmark, independently verify token
   boundaries, null links and one-to-many links before exporting gold
   links. Keep these reference documents out of resource induction and
   model training. No word-alignment gold score is claimed here.
6. Finalize the project, retain its revision log and verify hashes. Strict
   import blocks unresolved items, automated or anonymous approvals,
   incorrect language tags and specified origin warnings. Corrections to
   flagged originals require a traceable re-preparation and fresh review.
   Audit development and test files together with training. Never erase
   warnings to make an export pass.

### Reproduction commands

Use separate outputs for each experiment. The examples assume installed
integration branches, original prepared JSONL and one dictionary and
vector file for the chosen pair. For human-aligned input run preserve first.

```sh
biembed-sentence-align prepared/proposals.jsonl blind.jsonl --method preserve --check-direction
python -m bhaashik.align.review
# Export the two independently labeled samples from the reviewer.
python -m biembed.corpus_repair.calibration labels.jsonl profile.json --validation validation-labels.jsonl
python -m biembed.corpus_repair.benchmark source.txt hindi.txt dictionary.json vectors.json --blocks 100 --seed 42
biembed-sentence-align prepared/proposals.jsonl candidate.jsonl --method dp --gap-aware --direction-profile profile.json --dictionary dictionary.json --vectors vectors.json
python -m bhaashik.align.parallel start-review candidate.jsonl review.json
# Review in the browser and download the completed project as checked.json.
python -m bhaashik.align.parallel finalize checked.json exported
bhaashik-review-import exported --strict-languages bho_Deva hin_Deva --holdout dev.jsonl --holdout test.jsonl --output train.jsonl
```

Replace bho_Deva with mai_Deva or mag_Deva as appropriate. The benchmark
records hashes and the sampling seed. Archive the input manifest, resources,
profile, reviewer project, approvals and split audit with the release.
The [alignment guide](https://github.com/bhaashik/BhaashikEmbedAlign/blob/refactor/corpus-alignment/docs/SENTENCE_ALIGNMENT.md)
and [MT data contract](data.md) describe formats and compatibility.

## 8. Phase 3 document reconstruction and provisional allocation

A later pass traced each archive pair against the two sets of original
part-1 document lines, including the WX variant. Exact normalized text
had to identify both sides at one unique matching position. No content
or language direction was automatically changed.

| Pair | Same line | Ambiguous | Missing | Pending after reservations |
|---|---:|---:|---:|---:|
| Bhojpuri | 5,950 | 2,268 | 0 | 2,284 |
| Maithili | 8,106 | 900 | 47 | 2,758 |
| Magahi | 1,628 | 181 | 1 | 547 |

The earlier window-based direction samples shared 11 uniquely traced
source documents between calibration and validation. Reserve all original
sample IDs, texts and candidate documents, including ambiguous matches.
This blocked 10,095 of 15,684 traceable records through connected groups.
The replacement blind queues each contain 100 examples per language,
drawn from reserved material with disjoint documents and normalized texts.
These queues supersede the earlier window-based samples.

The provisional 80/10/10 plan used seed 42 and 122 independent groups.
It allocated 4,480 candidate IDs to training, 567 to development and 542
to test. All 5,589 remain pending. These are planning counts only.
Do not evaluate with the Phase 2 pilot resources on this proposed test
split. They may have encountered those texts. Rebuild resources after
freezing the reviewed splits. See [release procedure](data.md#reproducible-reviewed-releases).

## 9. Phase 3.5 recovery against the frozen plan

The ordered traces were screened for a unique common line or a unique
position supported by both neighbouring pairs. Previously occupied or
multiply claimed positions were excluded. Every alternative document,
including alternatives disfavoured by context, participated in leakage
checks. The original exclusions and both replacement direction queues
remained protected alongside development and test.

| Pair | Position suggestions | Protected | Repeats | Additional pending |
|---|---:|---:|---:|---:|
| Bhojpuri | 15 | 6 | 2 | 7 |
| Maithili | 340 | 292 | 21 | 27 |
| Magahi | 19 | 14 | 0 | 5 |
| Total | 374 | 312 | 23 | 39 |

No original reserve was released. All 39 candidates still need bilingual
verification. Seventeen have expected marker direction, sixteen uncertain
and six mixed. No direction was automatically swapped. The original 5,589
pending rows and 4,480/567/542 provisional allocation are unchanged.
An independent exact-overlap check on the additional projects found no
shared protected ID, normalized text or candidate document. A second
build reproduced the pending file and report byte for byte.

## 10. Phase 4 utilization and training readiness

The frozen allocation remained at 4,480 train, 567 dev and 542 test
candidates. Review queues are separate by language direction and split.
No human judgments were inferred from document matching.

### Reserve sensitivity

Starting from the Phase 3 reserved pool, resample calibration and validation
separately by document with seed 42, without using model predictions.
Recompute full document and both-side text components across 15,684
traceable pairs. The table measures how many of the original 10,095
exclusions would fall outside that hypothetical reserve. Original dev
and test IDs remain outside the proposed gains.

| Examples per language per queue | Bhojpuri | Maithili | Magahi | Hypothetical total |
|---|---:|---:|---:|---:|
| 100 | 0 | 0 | 152 | 152 |
| 50 | 0 | 86 | 225 | 311 |
| 25 | 145 | 505 | 444 | 1,094 |

The comparison replaces the original broad reserve with two new samples.
The samples are not nested. A quota of 25 gives little evidence on rare
errors. Shrinking a sample cannot undo previous exposure. No original
reserve was retired. Use this analysis for designing a future independent
corpus collection only.

### Additional repeated-block review

Examine repeated bilingual three-line contexts at all alternate locations.
Keep a provisional representative and all candidate documents and member
IDs. Screen against the original exclusions, dev, test and both updated
direction queues. Also compare with Phase 3.5 additions.

| Pair | Repeated groups | Protected | Additional pending |
|---|---:|---:|---:|
| Bhojpuri | 1,102 | 1,035 | 67 |
| Maithili | 231 | 191 | 40 |
| Magahi | 53 | 53 | 0 |

These 107 groups are separate from the 39 previous suggestions. Manual
resolution is necessary before assigning a definitive source document.
The exact-overlap audit cannot rule out paraphrases or missing provenance.

### MT checks

Copying the source verbatim into the hypothesis on pending dev rows gives
a diagnostic of surface similarity. SacreBLEU 2.4.3 used case-sensitive
13a BLEU and chrF++ with word order 2.

| Direction | Dev rows | Copy BLEU | Copy chrF++ |
|---|---:|---:|---:|
| Bhojpuri to Hindi | 228 | 13.09 | 43.17 |
| Maithili to Hindi | 285 | 8.21 | 37.50 |
| Magahi to Hindi | 54 | 20.94 | 51.46 |

These scores use unverified references. They cannot establish translation
quality. Offline smoke tests used synthetic sentences, a tiny random
M2M100 model and an NLLB tokenizer. Each route completed one CPU LoRA step,
evaluation, checkpoint export, reload and generation. Pretrained model
weights were unavailable. A trained baseline and independently adjudicated
reference scores are still required. No private test translations were scored.
