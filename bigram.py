import torch
import torch.nn as nn
from torch.nn import functional as F

from tokenizer import CharTokenizer

# settings aka hyperparameters
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
block_size = 8        # amount of characters in each chunk
batch_size = 32       # amount of chunks we look at in parallel
max_iters = 3000      # amount of steps for training
eval_interval = 500   # print the loss every 500 steps
eval_iters = 100      # amount of batches to average when we measure loss
learning_rate = 1e-2  # how much each learning step actually is
torch.manual_seed(1337)
print("device:", device)

# load data and turn it into numbers
train_text = open("data/train.txt", encoding="utf-8").read()
val_text = open("data/val.txt", encoding="utf-8").read()
tok = CharTokenizer(set(train_text))
train_data = torch.tensor(tok.encode(train_text), dtype=torch.long)
val_data = torch.tensor(tok.encode(val_text), dtype=torch.long)
print("vocab size:", tok.vocab_size)

# get a random batch of chunks
def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

xb, yb = get_batch("train")
print(xb.shape, yb.shape)
print("input: ", repr(tok.decode(xb[0].tolist())))
print("target:", repr(tok.decode(yb[0].tolist())))