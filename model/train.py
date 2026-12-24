"""Train Yery 3.5 from random weights, then export it for the browser."""

import json
import math
import os
import random
import re
import time
from array import array
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch import nn

DIM, LAYERS, HEADS, BLOCK, MERGES, BATCH = 192, 6, 6, 256, 768, 32
USER, BOT, END = 256 + MERGES, 257 + MERGES, 258 + MERGES
VOCAB = END + 1
CHUNK = re.compile(r"\s*\S+|\s+")


def merge(ids, pair, new):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(text):
    words = [(list(w.encode()), n) for w, n in Counter(CHUNK.findall(text)).items()]
    merges = []
    for step in range(MERGES):
        pairs = Counter()
        for ids, n in words:
            for pair in zip(ids, ids[1:]):
                pairs[pair] += n
        best = max(pairs, key=pairs.get)
        merges.append(best)
        words = [(merge(i, best, 256 + step) if best[0] in i else i, n) for i, n in words]
    return merges


def make_encoder(merges):
    rank = {pair: i for i, pair in enumerate(merges)}
    cache = {}

    def chunk_ids(chunk):
        ids = list(chunk.encode())
        while len(ids) > 1:
            pair = min(zip(ids, ids[1:]), key=lambda p: rank.get(p, len(rank)))
            if pair not in rank:
                break
            ids = merge(ids, pair, 256 + rank[pair])
        return ids

    def encode(text):
        out = []
        for c in CHUNK.findall(text):
            if c not in cache:
                cache[c] = chunk_ids(c)
            out += cache[c]
        return out

    return encode


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(DIM), nn.LayerNorm(DIM)
        self.qkv = nn.Linear(DIM, 3 * DIM, bias=False)
        self.proj = nn.Linear(DIM, DIM, bias=False)
        self.up = nn.Linear(DIM, 4 * DIM, bias=False)
        self.down = nn.Linear(4 * DIM, DIM, bias=False)

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = (p.view(b, t, HEADS, -1).transpose(1, 2)
                   for p in self.qkv(self.ln1(x)).chunk(3, dim=-1))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, DIM))
        return x + self.down(F.gelu(self.up(self.ln2(x)), approximate="tanh"))


class Yery(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok, self.pos = nn.Embedding(VOCAB, DIM), nn.Embedding(BLOCK, DIM)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = nn.LayerNorm(DIM)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.normal_(p, std=0.02)

    def forward(self, ids):
        x = self.tok(ids) + self.pos.weight[: ids.shape[1]]
        for block in self.blocks:
            x = block(x)
        return self.norm(x) @ self.tok.weight.T


def conversations():
    easy = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k")
    easy = next(v for k, v in easy.items() if k.startswith("train"))
    big = load_dataset("HuggingFaceTB/smol-smoltalk", split="train").shuffle(seed=1)
    chats = [r["messages"] for r in easy] * 5
    for row in big:
        if sum(len(m["content"]) for m in row["messages"]) < 1500:
            chats.append(row["messages"])
        if len(chats) >= 70000:
            break
    random.shuffle(chats)
    return [[m for m in c if m["role"] in ("user", "assistant")] for c in chats]


def main():
    minutes = float(os.getenv("MINUTES", "300"))
    random.seed(1)
    torch.manual_seed(1)
    chats = conversations()
    sample = "".join(m["content"] for c in chats[:4000] for m in c)[:1_500_000]
    merges = train_bpe(sample)
    encode = make_encoder(merges)
    data = array("H")
    for chat in chats:
        for m in chat:
            data.append(USER if m["role"] == "user" else BOT)
            data.extend(encode(m["content"]))
            data.append(END)
    data = torch.frombuffer(data, dtype=torch.uint16)
    split = int(len(data) * 0.99)
    train, val = data[:split], data[split:]

    def batch(source):
        starts = torch.randint(len(source) - BLOCK - 1, (BATCH,)).tolist()
        xy = torch.stack([source[s : s + BLOCK + 1] for s in starts]).long()
        return xy[:, :-1], xy[:, 1:]

    def loss_on(source):
        x, y = batch(source)
        return F.cross_entropy(model(x).flatten(0, 1), y.flatten())

    model = Yery()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    start, step = time.time(), 0
    while (done := (time.time() - start) / (minutes * 60)) < 1:
        warm = min(1, (step + 1) / 200)
        for group in opt.param_groups:
            group["lr"] = 1e-3 * warm * (0.1 + 0.45 * (1 + math.cos(math.pi * done)))
        loss = loss_on(train)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 200 == 0:
            with torch.no_grad():
                v = sum(loss_on(val).item() for _ in range(5)) / 5
            print(f"step {step} train {loss.item():.3f} val {v:.3f}", flush=True)
        step += 1
    export(model.eval(), merges)


def export(model, merges):
    out = Path("export")
    out.mkdir(exist_ok=True)
    weights = []
    with open(out / "model.bin", "wb") as f:
        for name, p in model.state_dict().items():
            f.write(p.contiguous().numpy().astype("<f4").tobytes())
            weights.append([name, p.numel()])
    meta = dict(dim=DIM, layers=LAYERS, heads=HEADS, block=BLOCK, user=USER,
                bot=BOT, end=END, merges=merges, weights=weights)
    (out / "model.json").write_text(json.dumps(meta))
    ids = [USER, *make_encoder(merges)("Hello! How are you?"), END, BOT]
    with torch.no_grad():
        logits = model(torch.tensor([ids]))[0, -1].tolist()
    check = dict(text="Hello! How are you?", ids=ids, logits=logits)
    (out / "parity.json").write_text(json.dumps(check))


if __name__ == "__main__":
    main()
