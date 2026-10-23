import re

import tiktoken


def tokenize(s: str) -> list[str]:
    tokens = re.split(r'([,.:;?_!"()\']|--|\s)', s)
    return [t for t in tokens if t.strip()]


def verdictTokenizer():
    with open("data/the-verdict.txt", "r", encoding="utf-8") as f:
        raw = f.read()
        preprocessed = tokenize(raw)
        all_tokens = sorted(set(preprocessed))
        all_tokens.extend(["<|endoftext|>", "<|unk|>"])
        vocab = {token: integer for integer, token in enumerate(all_tokens)}
        return SimpleTokenizerV1(vocab)


def gpt2BPETokenizer():
    return tiktoken.get_encoding("gpt2")


class SimpleTokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {v: k for k, v in vocab.items()}

    def encode(self, text: str) -> list[int]:
        preprocessed = tokenize(text)
        preprocessed = [
            item if item in self.str_to_int else "<|unk|>" for item in preprocessed
        ]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids: list[int]) -> str:
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(
            r'\s+([,.?!"()\'])', r"\1", text
        )  # Remove whitespace before punctuation
        return text
