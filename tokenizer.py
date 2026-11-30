class CharTokenizer:
    def __init__(self, chars):
        self.chars = sorted(chars)
        self.string_to_int = {ch: i for i, ch in enumerate(self.chars)}
        self.int_to_string = {i: ch for i, ch in enumerate(self.chars)}

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, s):
        return [self.string_to_int[c] for c in s if c in self.string_to_int]

    def decode(self, ids):
        return "".join(self.int_to_string[i] for i in ids)


if __name__ == "__main__":
    text = open("data/train.txt", encoding="utf-8").read()
    tok = CharTokenizer(set(text))
    print("vocab size:", tok.vocab_size)

    ids = tok.encode("TITLE: Lost in Translation")
    print(ids)
    print(tok.decode(ids))