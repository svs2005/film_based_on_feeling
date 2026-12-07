import json
import re
from collections import Counter

WORD_PATTERN = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^A-Za-z0-9\s]+|\s+")


def get_pair_counts(ids, counts=None, weight=1): #counts neighboring pairs and how many times they occur

    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + weight
    return counts


def merge(ids, pair, new_id): #every time the pair occurs, replace it with new_id
   
    out = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out

class BPETokenizer:
    def __init__(self):
        self.merges = {}                                   # (a, b) = new id
        self.vocab = {i: bytes([i]) for i in range(256)}   # id = the bytes it stands for
        self.cache = {}

    @property
    def vocab_size(self):
        return len(self.vocab)

    def train(self, text, vocab_size, verbose=False):
        word_counts = Counter(WORD_PATTERN.findall(text))
        words = [(list(w.encode("utf-8")), n) for w, n in word_counts.items()]

        for new_id in range(256, vocab_size):
            counts = {}
            for ids, n in words:
                get_pair_counts(ids, counts, weight=n)
            if not counts:
                break
            pair = max(counts, key=counts.get)
            words = [(merge(ids, pair, new_id), n) for ids, n in words]
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            if verbose and (new_id - 256) % 100 == 0:
                print(f"merge {new_id - 255}: {self.vocab[new_id]!r} (seen {counts[pair]} times)")

    def _encode_word(self, word):
        if word in self.cache:
            return self.cache[word]
        ids = list(word.encode("utf-8"))
        while len(ids) >= 2:
            counts = get_pair_counts(ids)
            pair = min(counts, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        self.cache[word] = ids
        return ids

    def encode(self, text):
        ids = []
        for word in WORD_PATTERN.findall(text):
            ids.extend(self._encode_word(word))
        return ids

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def to_list(self):
        return [[a, b, new_id] for (a, b), new_id in self.merges.items()]

    @classmethod
    def from_list(cls, merges):
        tok = cls()
        for a, b, new_id in merges:
            tok.merges[(a, b)] = new_id
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        return tok

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_list(), f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_list(json.load(f))