import os
import time

from bpe_tokenizer import BPETokenizer

VOCAB_SIZE = 2000
SAMPLE_CHARS = 5_000_000  

text = open("data/train.txt", encoding="utf-8").read()
sample = text[:SAMPLE_CHARS]

start = time.time()
tok = BPETokenizer()
tok.train(sample, VOCAB_SIZE, verbose=True)
print(f"trained in {time.time() - start:.0f}s")

os.makedirs("tokenizers", exist_ok=True)
tok.save("tokenizers/bpe_2000.json")

# how short does the text get
check = text[:200_000]
n_tokens = len(tok.encode(check))
print(f"characters per token: {len(check) / n_tokens:.2f}")

# what did it learn
example = "TITLE: The Detective's Daughter\nPLOT: The police searched the river."
print([tok.decode([i]) for i in tok.encode(example)])

longest = sorted(tok.vocab.values(), key=len, reverse=True)[:20]
print("longest tokens:", [t.decode("utf-8", errors="replace") for t in longest])