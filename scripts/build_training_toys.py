"""Rebuild the standalone training lessons from the checked-in MT implementation."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("data", "multilingual", "checkpoint_storage", "modeling", "evaluation")


def build(lora):
    name = "Toy04-LoRA" if lora else "Toy03-Training"
    cells = []

    def md(text):
        cells.append(
            {
                "cell_type": "markdown",
                "source": text.strip().splitlines(True),
                "metadata": {},
            }
        )

    def code(text, hidden=False):
        cells.append(
            {
                "cell_type": "code",
                "source": text.strip().splitlines(True),
                "metadata": {"jupyter": {"source_hidden": True}, "cellView": "form"}
                if hidden
                else {},
                "execution_count": None,
                "outputs": [],
            }
        )

    md(
        (
            "# Toy04 · Fine-tune with LoRA and evaluate\n\nFirst train a tiny base on simple phrases. Freeze its weights, learn small low-rank updates to the attention layers on a second dataset, then evaluate the merged model. This lesson runs independently of Toy03."
            if lora
            else "# Toy03 · Train a miniature translator from scratch\n\nStart with random weights, update every layer and compare translations before and after training."
        )
        + """

This is a **real optimization run on invented text**. It uses Bhaashik's training, translation and evaluation functions with a tiny M2M100 network and NLLB tokenizer. It does not download pretrained weights, use R1 or require a token. Poor or blank translations are possible. The goal is to practice the workflow.

## 1. Choose a kernel and work folder

Use a fresh Python 3.11 or 3.12 environment with the project training dependencies. See the [Lightning terminal guide](../docs/lightning-terminal.md). In a dedicated notebook kernel with PyTorch 2.6 already installed, this optional setup cell installs the other dependencies. If PyTorch is missing install it first using the [official selector](https://pytorch.org/get-started/locally/). Restart the kernel after installing. The default uses CPU. To try CUDA change USE_GPU before running any imports in a new kernel.

Run each code cell with Shift+Enter. The long helper cell embeds project code so you can skip reading it. On a second attempt start a new run. To recover after a restart, follow step 5 instead."""
    )
    code("""# Leave False if the terminal setup or a previous installation is complete.
INSTALL = False
if INSTALL:
    import subprocess, sys
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'transformers==4.46.3',
                    'datasets==3.1.0', 'accelerate==1.1.1', 'peft==0.13.2',
                    'sentencepiece==0.2.0', 'sacrebleu==2.4.3',
                    'numpy==1.26.4', 'pyarrow==18.1.0', 'protobuf>=6.33.5,<8'], check=True)
    print('Restart, leave INSTALL off and continue below.')""")
    code(
        """import os, sys, tempfile, json, math, importlib, uuid
from pathlib import Path

# Edit the defaults here in a notebook. The terminal runner supplies these values.
USE_GPU = globals().get('_toy_gpu', False)
# For persistent storage set this to an existing private directory outside Git.
WORK_ROOT = globals().get('_toy_root', '')
# Only set this to a trusted run directory created by this same lesson.
RESTORE = globals().get('_toy_restore', '')
MODE = '"""
        + ("lora" if lora else "full")
        + """'
if 'torch' in sys.modules and sys.modules['torch'].cuda.is_initialized():
    raise RuntimeError('Restart the kernel before choosing CPU or GPU.')
if not USE_GPU:
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.update(HF_HUB_OFFLINE='1', USE_TF='0', USE_FLAX='0', TOKENIZERS_PARALLELISM='false')
root = Path(RESTORE or WORK_ROOT or tempfile.gettempdir()).expanduser().resolve()
if not root.is_dir() or any((p/'.git').is_file() or (p/'.git/HEAD').is_file() for p in [root, *root.parents]):
    raise ValueError('Use an existing private directory outside Git.')
run = root if RESTORE else Path(tempfile.mkdtemp(prefix='toy-'+MODE+'-', dir=root))
print('Record this run path for recovery', run)
import torch
torch.set_num_threads(1)
if torch.cuda.is_available() != USE_GPU:
    raise RuntimeError('Check the CUDA kernel and restart. CPU mode works for both lessons.')
print('Device', torch.cuda.get_device_name() if USE_GPU else 'CPU')"""
    )
    source = {m: (ROOT / "src/bhaashik" / f"{m}.py").read_text() for m in MODULES}
    code(
        """#@title Embedded project modules · run unchanged
# Load the bundled source in a fresh package, never code from a saved checkpoint.
pkg = Path(tempfile.mkdtemp()) / ('toy_' + uuid.uuid4().hex)
pkg.mkdir()
(pkg/'__init__.py').touch()
modules = """
        + repr(source)
        + """
for module, text in modules.items():
    (pkg/(module+'.py')).write_text(text, encoding='utf8')
sys.path.insert(0, str(pkg.parent))
data = importlib.import_module(pkg.name+'.data')
model = importlib.import_module(pkg.name+'.modeling')
storage = importlib.import_module(pkg.name+'.checkpoint_storage')
evaluation = importlib.import_module(pkg.name+'.evaluation')
print('Project functions ready')""",
        True,
    )
    md("""## 2. Make disjoint training, development and test sets

Each sentence describes a colored object. Training updates weights. Development loss selects a checkpoint. Test sentences are reserved until the final comparison. We hold out combinations rather than individual words. Every pair has a unique ID and document. The audit rejects leaks across splits.""")
    code("""if RESTORE:
    raise RuntimeError('Recovery mode. Skip steps 2–4 and continue at step 5.')
objects = [('ball','गेंद'), ('box','डिब्बा'), ('book','किताब'), ('bag','बैग')]
# Use fixed feminine/masculine-independent color words in a simple label exercise.
colors = [('red','लाल'), ('pink','गुलाबी'), ('orange','नारंगी'), ('yellow','पीत')]
sets = {'train': [], 'dev': [], 'test': []}
if MODE == 'lora':
    sets['foundation'] = []
for i,(en,hi) in enumerate(colors):
    for j,(noun,translation) in enumerate(objects):
        key = f'pair-{i}-{j}'
        split = 'dev' if (i,j) in [(0,0),(1,1)] else 'test' if (i,j) in [(2,2),(3,3)] else 'train'
        sets[split].append((key, en+' '+noun, hi+' '+translation))
# The LoRA base sees each word in a different combination, never a held-out pair.
if MODE == 'lora':
    sets['foundation'] = [(f'cup-{i}', x+' cup', y+' कप') for i,(x,y) in enumerate(colors)]
    sets['foundation'] += [(f'purple-{i}', 'purple '+x, 'बैंगनी '+y) for i,(x,y) in enumerate(objects)]
paths = {}
for split, pairs in sets.items():
    path = run / (split+'.jsonl')
    with path.open('x', encoding='utf8') as out:
        for key, source, target in pairs:
            row = dict(id=key, document_id=key, source=source, target=target,
                       source_lang='eng_Latn', target_lang='hin_Deva')
            print(json.dumps(row, ensure_ascii=False), file=out)
    paths[split] = str(path)
audit = data.audit(paths, reject_within_split_duplicates=True)
print('Rows by split', audit['counts'])
print('First training example', sets['train'][0])""")
    md("""## 3. Create the starting model

Fit SentencePiece on training text only. A tokenizer maps text to numbers. This network uses one encoder and one decoder layer. Fixing a seed makes the exercise easier to repeat. The base directory contains the unchanged starting point for the final comparison.""")
    code("""import sentencepiece as spm
from transformers import NllbTokenizer, M2M100Config, M2M100ForConditionalGeneration, set_seed
set_seed(42)
text = run/'vocabulary.txt'
training_sets = ['foundation'] if MODE == 'lora' else ['train']
text.write_text('\\n'.join(t for s in training_sets for _,x,y in sets[s] for t in (x,y)), encoding='utf8')
# NLLB adds a pad slot itself, so keep the standard SentencePiece special IDs.
spm.SentencePieceTrainer.train(input=str(text), model_prefix=str(run/'spm'), model_type='bpe', vocab_size=128,
    hard_vocab_limit=False, bos_id=1, pad_id=-1, eos_id=2, unk_id=0, minloglevel=2)
tok = NllbTokenizer(vocab_file=str(run/'spm.model'), src_lang='eng_Latn', tgt_lang='hin_Deva')
# Disable random layer skipping. Skipping the only decoder and encoder layers
# would also skip all trainable LoRA adapters in this tiny model.
shape = M2M100Config(vocab_size=len(tok), d_model=32, dropout=0.0, encoder_layerdrop=0, decoder_layerdrop=0, encoder_layers=1, decoder_layers=1,
    encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=64, decoder_ffn_dim=64,
    max_position_embeddings=64, pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id,
    eos_token_id=tok.eos_token_id, decoder_start_token_id=tok.eos_token_id)
base = run/'initial'
M2M100ForConditionalGeneration(shape).save_pretrained(base)
tok.save_pretrained(base)
# Keep complete epoch checkpoints on disk. These tiny files need much less space than NLLB.
cfg = dict(model=str(base), src_lang='eng_Latn', tgt_lang='hin_Deva', seed=42,
           train_file=paths['train'], dev_file=paths['dev'], output_dir=str(run/'adapted'),
           mode=MODE, epochs=12, batch_size=2, gradient_accumulation_steps=1, max_length=32,
           precision='fp32', learning_rate=0.01, gradient_checkpointing=False,
           checkpoint_storage='working', checkpoint_model_only=False, checkpoint_limit=2,
           checkpoint_cleanup_on_success=False, checkpoint_min_free_gib=0.1)
assert max(tok.get_vocab().values()) < shape.vocab_size
print('Vocabulary size including language tags', len(tok))""")
    if lora:
        md("""### 3b. Train a small base before fine-tuning

This first stage updates all weights on eight separate two-word phrases. The next stage will use its exported model, freeze the base and adapt only low-rank matrices. Development examples are used for model selection in both stages. Never use the test set to select settings.""")
        code("""foundation = dict(cfg, mode='full', train_file=paths['foundation'],
                  output_dir=str(run/'foundation-model'), epochs=12)
data.write_json(run/'foundation.json', foundation)
print('Base development loss', model.train(run/'foundation.json')['eval_loss'])
cfg.update(model=foundation['output_dir'], lora_rank=4)""")
    md("""## 4. Learn for one epoch and pause

One epoch means one pass over training data. This lesson deliberately stops **after** the trainer saves its first complete epoch. A temporary callback simulates interruption without turning off the machine or changing the twelve-epoch learning-rate schedule. Keep the entire run folder. The test set still has no role in training.""")
    code("""from unittest.mock import patch
cfg['split_sha256'] = audit['sha256']
cfg['toy_device'] = 'cuda' if USE_GPU else 'cpu'
data.write_json(run/'train.json', cfg)
# The ordinary project callback runs first. Only this demonstration pauses.
original_callback = storage.create_backup_callback
class PauseLesson(Exception):
    pass

def pause_on_save(config):
    callback = original_callback(config)
    ordinary_save = callback.on_save
    def after_save(*args, **kwargs):
        ordinary_save(*args, **kwargs)
        raise PauseLesson()
    callback.on_save = after_save
    return callback

with patch.object(storage, 'create_backup_callback', pause_on_save):
    try:
        model.train(run/'train.json')
    except PauseLesson:
        print('Epoch saved. Continue at step 5.', run)
    else:
        raise RuntimeError('Expected an epoch checkpoint. Check the training settings.')""")
    md("""## 5. Inspect and resume

Continue here immediately. To simulate a real restart, save the printed folder path, restart the kernel, repeat step 1 with RESTORE set to that path, run the embedded helper and skip steps 2–4. Use the same device and package versions. In step 1 replace the entire RESTORE assignment with RESTORE = '/your/exact/run/path'. Never load untrusted Trainer files. Optimizer and RNG state can contain executable serialized objects.

A complete checkpoint stores the weights or adapter, optimizer, learning-rate scheduler, random state and trainer progress. The optimizer remembers how past gradients influenced updates. Reusing only the exported weights starts a new training run.""")
    code("""cfg = json.loads((run/'train.json').read_text())
output = run/'adapted'
if cfg['mode'] != MODE or cfg['output_dir'] != str(output):
    raise ValueError('Choose the original run in the matching notebook.')
if cfg['toy_device'] != ('cuda' if USE_GPU else 'cpu'):
    raise ValueError('Use the same device type for the restart.')
for split, expected in cfg['split_sha256'].items():
    if data.file_hash(run/(split+'.jsonl')) != expected:
        raise ValueError('Input changed. Restore the original toy folder.')
if (output/'run_manifest.json').exists():
    raise RuntimeError('This run already finished. Use a new run for more practice.')
checkpoints = sorted((output/'checkpoints').glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1]))
if not checkpoints:
    raise RuntimeError('No epoch saved yet. Complete step 4 first.')
checkpoint = checkpoints[-1]
required = ['trainer_state.json','optimizer.pt','scheduler.pt','rng_state.pth']
required += ['adapter_model.safetensors','adapter_config.json'] if MODE=='lora' else ['model.safetensors']
for name in required:
    if not (checkpoint/name).is_file() or not (checkpoint/name).stat().st_size:
        raise ValueError('Incomplete checkpoint. Missing '+name)
state = json.loads((checkpoint/'trainer_state.json').read_text())
print('Resuming optimizer step', state['global_step'], 'of', state['max_steps'])
data.write_json(run/'resume.json', dict(cfg, resume_from_checkpoint=str(checkpoint)))
metrics = model.train(run/'resume.json')
print('Selected model development loss', metrics['eval_loss'])""")
    md("""## 6. Check progress and evaluate the exported model

The trainer exports the checkpoint selected by development loss. In LoRA mode the adapter is merged for inference. Inspect the number of trainable parameters and the loss curve. Lower loss is useful but does not guarantee better translations.""")
    code("""manifest = json.loads((run/'adapted/run_manifest.json').read_text())
print('Parameters updated', manifest['trainable_parameters'], 'of', manifest['total_parameters'])
history = json.loads((run/'adapted/trainer_history.json').read_text())
for event in history:
    if 'eval_loss' in event:
        print('Step', event['step'], 'development loss', round(event['eval_loss'], 4))
expected_steps = cfg['epochs'] * math.ceil(manifest['data']['counts']['train'] / cfg['batch_size'])
assert max(e['step'] for e in history) == expected_steps, 'Training ended too early.'
assert math.isfinite(manifest['dev']['eval_loss'])""")
    code("""# Generate both systems on exactly the same untouched test inputs.
results = Path(tempfile.mkdtemp(prefix='evaluation-', dir=run))
for name, folder in [('baseline', cfg['model']), ('candidate', cfg['output_dir'])]:
    model.translate(folder, 'eng_Latn', 'hin_Deva', run/'test.jsonl', results/(name+'.jsonl'),
                    batch_size=2, max_length=32, max_new_tokens=16, beams=1)
scores = evaluation.evaluate(results/'candidate.jsonl', results/'metrics.json',
                             baseline=results/'baseline.jsonl', samples=20, seed=42)
for name in ('baseline','candidate'):
    rows = data.read_jsonl(results/(name+'.jsonl'), predictions=True)
    values = evaluation.metrics([r['prediction'] for r in rows], [r['target'] for r in rows])
    print(name, 'BLEU', round(values['bleu'], 2), 'chrF++', round(values['chrfpp'], 2))
    for r in rows:
        print(r['source'], '→', r['prediction'] or '[empty]', '| reference', r['target'])
print('Detailed metrics and paired intervals', results/'metrics.json')""")
    md("""## 7. Interpret and keep your results

Both test examples are short. BLEU can be zero even for partial matches because longer word sequences are absent. chrF++ also measures character overlap. Twenty resamples on two examples cannot establish significance. Do not use these scores as research evidence or tune on the test rows.

Keep the printed run directory on private persistent storage. To create the Toy02-style dashboard from the two prediction files, use the portable evaluation toolkit in a terminal. Replace the paths and choose a fresh output directory.

```bash
python dashboard.pyz /path/to/candidate.jsonl /private/new-review --baseline /path/to/baseline.jsonl
python publication.pyz /private/new-review/analysis.json /private/new-notes --toy
```

**Exercise** — Start a new lesson and change the learning rate before step 4. Compare development loss only. Keep the final test set out of that exercise. For licensed models and real data follow the separate Lightning instructions. Never substitute the pending R1 development set for training data.""")
    phase = "setup"
    for c in cells:
        if c["cell_type"] == "markdown":
            phase = {"## 2.": "train", "## 5.": "resume"}.get(
                "".join(c["source"])[:5], phase
            )
        else:
            c["metadata"]["tags"] = [phase]
    return name, {
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
                "language": "python",
            }
        },
        "cells": cells,
    }


if __name__ == "__main__":
    for lora in (False, True):
        name, nb = build(lora)
        (ROOT / "notebooks" / (name + ".ipynb")).write_text(
            json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf8"
        )
