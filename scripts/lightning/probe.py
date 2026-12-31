import math
import sys
import tempfile
from pathlib import Path

import torch
from bhaashik.align.backends.transformers import TransformersAlignWrapper
from bilingual_embeddings.pretrain.losses import LexicalAnchorPair, lexical_anchor_loss
from transformers import BertConfig, BertModel, BertTokenizerFast

d = sys.argv[1]
torch.manual_seed(42)
x = torch.eye(2, device=d, requires_grad=True)
loss = lexical_anchor_loss(x, [LexicalAnchorPair(0, 1, 1.0, "a", "b")])
loss.backward()
assert loss.device.type == d and abs(loss.item() - 1) < 1e-5
assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
print("EmbedAlign", d, loss.item())
with tempfile.TemporaryDirectory() as tmp:
    vocab = Path(tmp) / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nred\nblue\n")
    BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(tmp)
    BertModel(
        BertConfig(
            vocab_size=7,
            hidden_size=16,
            num_attention_heads=2,
            intermediate_size=32,
            num_hidden_layers=2,
        )
    ).save_pretrained(tmp)
    a = TransformersAlignWrapper(tmp, align_layer=1, device=d)
    links = a.align_sentences_raw("red blue", "blue red")
    assert next(a.model.parameters()).device.type == d
    assert links and all(
        0 <= i < 2 and 0 <= j < 2 and math.isfinite(p) for i, j, p in links
    )
    print("PyAlign", d, links)
