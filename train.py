import argparse
import os
import time
from dataclasses import asdict

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer

# settings you can change from the command line
parser = argparse.ArgumentParser()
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

# data
train_text = open("data/train.txt", encoding="utf-8").read()
val_text = open("data/val.txt", encoding="utf-8").read()

if args.resume:
    ckpt = torch.load(args.out, map_location=device)
    tok = CharTokenizer(ckpt["chars"])
    cfg = GPTConfig(**ckpt["config"])
else:
    tok = CharTokenizer(set(train_text))
    cfg = GPTConfig(
        vocab_size=tok.vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
    )

train_data = torch.tensor(tok.encode(train_text), dtype=torch.long)
val_data = torch.tensor(tok.encode(val_text), dtype=torch.long)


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


# model
model = GPT(cfg).to(device)
if args.resume:
    model.load_state_dict(ckpt["model"])
n_params = sum(p.numel() for p in model.parameters())
print(f"{n_params / 1e6:.2f}M parameters | device: {device} | vocab: {tok.vocab_size}")

# training loop
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
start = time.time()

for step in range(args.max_iters + 1):
    if step % args.eval_interval == 0:
        losses = estimate_loss(model)
        print(f"step {step}: train {losses['train']:.3f} | val {losses['val']:.3f} | {time.time() - start:.0f}s")
    if step == args.max_iters:
        break

    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# save
os.makedirs(os.path.dirname(args.out), exist_ok=True)
torch.save({"model": model.state_dict(), "config": asdict(cfg), "chars": tok.chars}, args.out)
print(f"saved to {args.out}")