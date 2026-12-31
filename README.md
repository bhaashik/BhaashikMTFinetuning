# Bhaashik · Hindi-belt neural machine translation

[Lightning AI quickstart for all three repositories — CPU, GPU, checkpoint recovery and results import](scripts/lightning/README.md) from this branch. One toolkit runs all three projects. Start with CPU and import the private results JSON into the 16-check worksheet.

[Lightning AI checklist](docs/lightning-checklist.md) · [Interactive Lightning worksheet](docs/lightning-checklist-interactive.html)

D01 passed on all three reviewed branches. Review CPU lessons, imports and reporting. Require C12–C13 for Studio recovery, G02–G04 for GPU training and authorized G05 evidence for R1.

Download the raw HTML and open it locally. Start on CPU. Export the record before closing and keep it outside Git.

[Manual testing checklist](docs/manual-testing.md) · [Interactive worksheet](docs/manual-testing-interactive.html)

Test all three refactor branches on Lightning CPU first, then GPU. Download the raw HTML file and open it locally. Export the record before closing and keep it outside Git.

[Lightning terminal guide](docs/lightning-terminal.md) covers CPU and GPU machines, cost comparisons, installation, training, checkpoint recovery and shutdown.

[Prepare publication tables and figures](docs/publication.md) · [Troubleshooting](docs/troubleshooting.md)

For a worked example, run Toy02 through step 6. For private development
results, run [Phase 5.6 R1](notebooks/Phase56-R1.ipynb) step 12 after
step 10 or optional reviewer aggregation in step 11. Keep the four files
in the publication ZIP together and review disclosure risks before sharing.

For training practice, run [Toy03](notebooks/Toy03-Training.ipynb) for full training or [Toy04](notebooks/Toy04-LoRA.ipynb) for LoRA. Both include checkpoint recovery and evaluation on invented examples. Use `python scripts/training_toy.py --help` for terminal instructions.

New to translation evaluation? Try [a tiny translator](notebooks/Toy01-Translation.ipynb) and [error review with a dashboard](notebooks/Toy02-ErrorReview.ipynb). Both run independently on CPU using invented examples. The second installs missing dependencies when necessary.

[Phase 5.6 GPU quickstarts](docs/phase56-quickstart.md) · [Full setup and review instructions](docs/phase56-colab-kaggle.md)

[Translation evaluation and offline error review](docs/analysis.md) includes paired scores, visual diagnostics and reviewer agreement.

Start with the [interactive task menu](scripts/ui/README.md) for MT, PyAlign and EmbedAlign. Run `python scripts/ui/launch.py` from this checkout.

## Project scope

See [Phase 1 review import](docs/data.md#import-a-phase-1-review) for checksummed PyAlign exports.

**BhaashikMTFinetuning prepares parallel sentence pairs, adapts translation
models and evaluates translation quality.** Use it to audit corpora, prevent
leakage between splits, run experiments and inspect prediction errors.

The toolkit covers NLLB, IndicTrans2 and BhashaVerse/OneNMT workflows.
Research focuses on corpus novelty, linguistic quality and provenance for
Bhojpuri, Maithili and Magahi, with exploratory experiments for Awadhi,
Braj, Nepali and Marwari.

| If you need to… | Start here |
| --- | --- |
| Prepare training and evaluation splits | Follow the [data guide](docs/data.md) to validate sentence pairs, language tags and provenance. |
| Adapt a model or compare translations | Follow the [experiment quick start](docs/quickstart.md). |
| Correct translations or sentence boundaries | Use the [PyAlign reviewer](https://github.com/bhaashik/BhaashikPyAlign/blob/refactor/reconcile-pyalign/docs/REVIEW.md) and import its approved MT JSONL. |
| Train bilingual embeddings or predict word links | Use [BhaashikEmbedAlign](https://github.com/bhaashik/BhaashikEmbedAlign). Sentence-level MT training can proceed without embeddings or A3 files. |

> **Full-finetuning checkpoint storage:** Trainer now defaults to
> model-only, minimally retained checkpoints in Kaggle scratch
> (`/kaggle/tmp`) rather than `/kaggle/working`. Optional verified
> Google Drive backup is available through rclone/Kaggle Secrets or
> a Colab-mounted Drive. See [checkpoint storage](docs/checkpoint-storage.md).

> **Data integrity and cleanup:** Repeated parallel pairs within a
> train/dev/test partition are allowed by default. Cross-split overlap
> and accidental splitting duplication remain mandatory errors. Set
> `reject_within_split_duplicates=True` in the first settings cell for
> strict corpus cleanup. An optional preview-first cleanup cell at the
> bottom of each model notebook removes only the named generated stage
> after exact confirmation. See [four-stage workflow](docs/four-stage-workflow.md).

## Four experiment stages

| Setting | Purpose | Default? |
|---|---|---|
| `stage="lowest_baseline"` | Untouched pretrained model; full dev/test translations, BLEU/chrF++, plots, review sheets and an independent ZIP | **Yes** |
| `stage="low_baseline"` | Real finetuning with per-epoch dev loss; afterwards full dev/test inference and comparison to Stage 1 | No |
| `stage="decoding_search"` | Try autoregressive decoding settings on dev; select once, then test | No |
| `stage="language_extension"` | Cautious tokenizer/tag extension with full embedding training | No |

**Archiving does not depend on training.** Every stage creates its own
manifest, prediction files, scores and ZIP. A partial or interrupted stage
is explicitly marked incomplete. Stages share the same data and split seed.

Read the **[four-stage guide](docs/four-stage-workflow.md)** for the exact
outputs, scientific interpretation and test-set caveats.

## Start with a notebook

Use the notebook for your model family:

- [NLLB notebook](notebooks/01_nllb_research.ipynb)
- [IndicTrans2 notebook](notebooks/03_indictrans2_adaptation.ipynb)
- [BhashaVerse/OneNMT notebook](notebooks/04_bhashaverse_adaptation.ipynb)
- [Original OneNMT preflight and repair notebook](notebooks/02_onenmt_preflight_repairs.ipynb)

**Edit just the one `EXPERIMENT` settings cell near the top** of a fresh
notebook, then execute cells in order. The notebook automatically clones the
GitHub repository if it is absent. Default Stage 1 requires real
source/target data paths and a selected inference model, but no finetuning.
The NLLB notebook defaults to native `bho_Deva → hin_Deva` language tags.

For Stage 2, change `stage` to `"low_baseline"` and
`allow_training` to `True`. Set `max_steps=-1` to complete the
chosen number of epochs. `finetune_mode="full"` updates all model
parameters; change to `"lora"` on smaller GPUs.

For a very small mechanics test, change `data_mode="example"`
(Bhojpuri→Hindi fixture). It is **not** suitable for scientific scores.

## Supported input data

- Two aligned UTF-8 text files, one source sentence and reference translation
  per corresponding line (`data_mode="aligned_text"`).
- A two-column tab-separated text file (`data_mode="tsv"`).
- One parallel JSONL file (`data_mode="jsonl"`).
- Existing `train.jsonl`, `dev.jsonl`, `test.jsonl`
  (`data_mode="pre_split"`).

Conversion never modifies the original files. A seeded splitter keeps
identical normalized source sentences and available document IDs together.
Data and output hashes, generated IDs and language tags are preserved.

## Practical usage and documentation

- [Kaggle/Colab operations](docs/notebook-platforms.md): clone location,
  attached datasets, GPU/Internet controls, Drive mounting, session outputs
  and saving ZIPs.
- [Full experiment settings](docs/experiment-guide.md): meaning and
  interactions of important fields. The **four-stage guide supersedes**
  older separate-baseline/reporting switches.
- [Input and split format](docs/data.md)
- [Multilingual tag adaptation](docs/multilingual-adaptation.md)
- [Pretraining corpus review](docs/pretraining-review.md)
- [Kaggle legacy guide](docs/kaggle.md), [Colab legacy guide](docs/colab.md),
  [Titan V guide](docs/titan-v.md)

Model-specific requirements: IndicTrans2 needs the reviewed official
IndicTransToolkit and explicit opt-in to custom model code. BhashaVerse
needs a verified HF MBart-compatible local checkpoint and original
SentencePiece/fairseq dictionary mapping, with upstream output-parity
checks. Adding a language tag alone does **not** establish new-language
translation ability.

Tests run using small synthetic checkpoints and mocked inference on CPU;
published-model GPU runtime, real data quality and linguistic evaluation
must be independently checked before research claims.

## Code layout

```text
BhaashikMTFinetuning/
  pyproject.toml
  README.md
  AGENTS.md
  notebooks/
  src/bhaashik/
  tests/
  docs/
  scripts/
  data/examples/
```

### Three-pair GPU development experiments

Use [the shared notebook](notebooks/05_bmm_gpu.ipynb) on Colab, Kaggle,
Lightning AI Studio or local CUDA. Read the [protocol](docs/bmm-experiments.md#phase-55-gpu-protocol)
before transferring private data or enabling IndicTrans2 custom code.

For current standalone runs, use [Phase56-R1.ipynb](notebooks/Phase56-R1.ipynb)
and the [step-by-step Colab, Kaggle, Lightning AI and local GPU guide](docs/phase56-colab-kaggle.md).
The [R1 development bundle](docs/phase56-r1.md) is distributed privately.
See [HANDOFF.md](HANDOFF.md) for cohort restrictions and remaining work.
