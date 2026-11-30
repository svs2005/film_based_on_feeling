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


# The model
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # table with 1 row per character and row i holds score
        # for every possible next character
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)  # shape (B, T, C)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :]                    # only last character matters
            probs = F.softmax(logits, dim=-1)            # scores to probabilities
            idx_next = torch.multinomial(probs, num_samples=1)  # pick one at random
            idx = torch.cat((idx, idx_next), dim=1)      # add it to the text so far
        return idx

model = BigramLanguageModel(tok.vocab_size).to(device)
logits, loss = model(xb, yb)
print("starting loss:", loss.item())

context = torch.tensor([tok.encode("TITLE:")], dtype=torch.long, device=device)
print(tok.decode(model.generate(context, max_new_tokens=100)[0].tolist()))

# measure loss fairly (average over many batches + no learning)
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

# training loop
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for step in range(max_iters):
    if step % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {step}: train loss {losses['train']:.3f}, val loss {losses['val']:.3f}")

    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# write something after training
context = torch.tensor([tok.encode("TITLE:")], dtype=torch.long, device=device)
print(tok.decode(model.generate(context, max_new_tokens=300)[0].tolist()))