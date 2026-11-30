
# load training txt
with open("data/train.txt", encoding="utf-8") as f:
    text = f.read()


# find every special character
chars = sorted(set(text))
vocab_size = len(chars)


# lookup tables + character <-> number
string_to_int = {ch: i for i, ch in enumerate(chars)}
int_to_string = {i: ch for i, ch in enumerate(chars)}


# encode and decode
def encode(s):
    return [string_to_int[c] for c in s]

def decode(ids):
    return "".join(int_to_string[i] for i in ids)

encoded_hello = encode("hello")


# turn the text into numbers
import torch
data = torch.tensor(encode(text), dtype=torch.long)

# average everything before you
import torch
from torch.nn import functional as F

T = 4  # 4 positions
tril = torch.tril(torch.ones(T, T))
print(tril)

scores = torch.zeros(T, T)
scores = scores.masked_fill(tril == 0, float("-inf"))
print(scores)

weights = F.softmax(scores, dim=-1)
print(weights)

x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])  # one value / position
print(weights @ x)