"""Lossless word tokenizer with a UTF-8 byte fallback."""
from collections import Counter
import re


class Tokenizer:
    pad, bos, eos = 0, 1, 2
    pattern = re.compile(r"\w+|[^\w\s]|\s+")

    def __init__(self, vocabulary=()):
        self.words = list(vocabulary)
        self.ids = {word: i for i, word in enumerate(self.words, 259)}

    @classmethod
    def fit(cls, texts, size=8192):
        if size < 259:
            raise ValueError("Vocabulary needs 259 reserved IDs")
        counts = Counter(piece for text in texts for piece in cls.pattern.findall(text))
        return cls(word for word, count in counts.most_common(size-259) if count >= 2)

    def encode(self, text):
        tokens = []
        for piece in self.pattern.findall(text):
            if piece in self.ids:
                tokens.append(self.ids[piece])
            else:
                tokens.extend(b + 3 for b in piece.encode())
        return tokens

    def decode(self, ids):
        buf = bytearray()
        for i in ids:
            if i >= 259:
                buf.extend(self.words[i-259].encode())
            elif i >= 3:
                buf.append(i-3)
        return buf.decode(errors="replace")
