"""Words as vectors. A small sentence encoder (all-MiniLM-L6-v2: 6 layers, 22M numbers, already in the local
Hugging Face cache) run here on the CPU with torch: no download, no service, nothing generated. It reads a sentence and
returns one 384-number unit vector; sentences that mean similar things get vectors with a high dot product.

The weights are read straight from model.safetensors (a JSON header, then raw float32), so no pickle runs; the word
pieces come from the cached tokenizer.json through the `tokenizers` package.
"""
import glob
import json
import os
import struct

import numpy as np

_HUB = os.path.expanduser("~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots")
_M = {}


def _load():
    if _M:
        return _M
    import torch
    from tokenizers import Tokenizer
    d = sorted(glob.glob(os.path.join(_HUB, "*")))[-1]
    cfg = json.load(open(os.path.join(d, "config.json")))
    with open(os.path.join(d, "model.safetensors"), "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        buf = f.read()
    W = {}
    for k, h in head.items():
        if k == "__metadata__" or h["dtype"] != "F32":
            continue
        a, b = h["data_offsets"]
        W[k] = torch.from_numpy(np.frombuffer(buf[a:b], dtype=np.float32).reshape(h["shape"]).copy())
    tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
    tok.enable_truncation(256)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    _M.update(W=W, tok=tok, cfg=cfg, torch=torch)
    return _M


def _ln(torch, x, w, b, eps):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), w, b, eps)


def encode(sentences, batch=64):
    """Unit vectors (n, 384), mean-pooled over word pieces, as sentence-transformers does for this model."""
    M = _load()
    torch, W, cfg, tok = M["torch"], M["W"], M["cfg"], M["tok"]
    H, nh, eps = cfg["hidden_size"], cfg["num_attention_heads"], cfg["layer_norm_eps"]
    hd = H // nh
    out = []
    with torch.no_grad():
        for i in range(0, len(sentences), batch):
            enc = tok.encode_batch([str(s) for s in sentences[i:i + batch]])
            ids = torch.tensor([e.ids for e in enc], dtype=torch.long)
            att = torch.tensor([e.attention_mask for e in enc], dtype=torch.float32)
            B, T = ids.shape
            x = (W["embeddings.word_embeddings.weight"][ids] + W["embeddings.position_embeddings.weight"][:T][None]
                 + W["embeddings.token_type_embeddings.weight"][0][None, None])
            x = _ln(torch, x, W["embeddings.LayerNorm.weight"], W["embeddings.LayerNorm.bias"], eps)
            bias = (1.0 - att)[:, None, None, :] * -1e9
            for L in range(cfg["num_hidden_layers"]):
                p = f"encoder.layer.{L}."

                def lin(name, z):
                    return z @ W[p + name + ".weight"].T + W[p + name + ".bias"]
                q = lin("attention.self.query", x).view(B, T, nh, hd).transpose(1, 2)
                k = lin("attention.self.key", x).view(B, T, nh, hd).transpose(1, 2)
                v = lin("attention.self.value", x).view(B, T, nh, hd).transpose(1, 2)
                a = torch.softmax(q @ k.transpose(-1, -2) / hd ** 0.5 + bias, dim=-1)
                ctx = (a @ v).transpose(1, 2).reshape(B, T, H)
                x = _ln(torch, x + lin("attention.output.dense", ctx), W[p + "attention.output.LayerNorm.weight"],
                        W[p + "attention.output.LayerNorm.bias"], eps)
                h = torch.nn.functional.gelu(lin("intermediate.dense", x))
                x = _ln(torch, x + lin("output.dense", h), W[p + "output.LayerNorm.weight"],
                        W[p + "output.LayerNorm.bias"], eps)
            pooled = (x * att[..., None]).sum(1) / att.sum(1, keepdim=True).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(pooled, dim=-1).numpy())
    return np.concatenate(out) if out else np.zeros((0, H), np.float32)


if __name__ == "__main__":
    S = ["run very fast", "sprint", "go as fast as you can", "walk slowly", "stroll", "lift the front left leg",
         "lift the front right leg", "raise your left front paw", "never leave the ground", "keep one foot down always",
         "the weather is nice today"]
    E = encode(S)
    sim = E @ E.T
    np.set_printoptions(precision=2, suppress=True, linewidth=160)
    for s, row in zip(S, sim):
        print(f"{s:28s}", row)
