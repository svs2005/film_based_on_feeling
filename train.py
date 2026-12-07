import argparse
import math  # 
import os
import time
from dataclasses import asdict

import torch

from bpe_tokenizer import BPETokenizer  
from model import GPT, GPTConfig
from tokenizer import CharTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--tokenizer", choices=["char", "bpe"], default="char")  
parser.add_argument("--bpe_file", default="tokenizers/bpe_2000.json")      
parser.add_argument("--block_size", type=int, default=128)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--n_embd", type=int, default=192)
parser.add_argument("--n_head", type=int, default=6)
parser.add_argument("--n_layer", type=int, default=4)
parser.add_argument("--dropout", type=float, default=0.2)
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--max_iters", type=int, default=2000)
parser.add_argument("--eval_interval", type=int, default=250)
parser.add_argument("--eval_iters", type=int, default=50)
parser.add_argument("--out", default="checkpoints/film_gpt.pt")
parser.add_argument("--resume", action="store_true")
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(1337)

train_text = open("data/train.txt", encoding="utf-8").read()
val_text = open("data/val.txt", encoding="utf-8").read()

# pick the tokenizer
if args.resume:
    ckpt = torch.load(args.out, map_location=device)
    kind = ckpt.get("tokenizer", "char")
    tok_data = ckpt.get("tokenizer_data", ckpt.get("chars"))
    cfg = GPTConfig(**ckpt["config"])
else:
    kind = args.tokenizer
    if kind == "char":
        tok_data = sorted(set(train_text))
    else:
        tok_data = BPETokenizer.load(args.bpe_file).to_list()

tok = CharTokenizer(tok_data) if kind == "char" else BPETokenizer.from_list(tok_data)

if not args.resume:
    cfg = GPTConfig(
        vocab_size=tok.vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
    )

print("encoding the text...")
train_data = torch.tensor(tok.encode(train_text), dtype=torch.long)
val_data = torch.tensor(tok.encode(val_text), dtype=torch.long)

# how many characters does one token cover for fair comparing
chars_per_token = len(val_text) / len(val_data)
print(f"tokenizer: {kind} | vocab: {tok.vocab_size} | characters per token: {chars_per_token:.2f}")


def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - cfg.block_size, (args.batch_size,))
    x = torch.stack([data[i : i + cfg.block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + cfg.block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def bits_per_char(loss):  
    return loss / math.log(2) / chars_per_token


model = GPT(cfg).to(device)
if args.resume:
    model.load_state_dict(ckpt["model"])
n_params = sum(p.numel() for p in model.parameters())
print(f"{n_params / 1e6:.2f}M parameters | device: {device}")

optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
start = time.time()

for step in range(args.max_iters + 1):
    if step % args.eval_interval == 0:
        losses = estimate_loss(model)
        print(
            f"step {step}: train {losses['train']:.3f} | val {losses['val']:.3f} "
            f"| val bits/char {bits_per_char(losses['val']):.3f} | {time.time() - start:.0f}s"  
        )
    if step == args.max_iters:
        break

    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
torch.save(
    {"model": model.state_dict(), "config": asdict(cfg), "tokenizer": kind, "tokenizer_data": tok_data},  
    args.out,
)
print(f"saved to {args.out}")