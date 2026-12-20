import re
from collections import Counter


TOKEN_RE = re.compile(r"[^\W_]+(?:-[^\W_]+)*|[.,!?;:()—–\"«»]", re.UNICODE)
PUNCT_NO_SPACE_BEFORE = {".", ",", "!", "?", ";", ":", ")"}
PUNCT_NO_SPACE_AFTER = {"(", "«"}

SPECIAL_TOKENS = ["<unk>", "<bos>", "<eos>"]
UNK_ID = 0
BOS_ID = 1
EOS_ID = 2


class Tokenizer:
    def __init__(self, vocab=None):
        self.vocab = list(vocab) if vocab is not None else list(SPECIAL_TOKENS)
        self.stoi = {tok: i for i, tok in enumerate(self.vocab)}

    @staticmethod
    def tokenize(text: str) -> list[str]:
        if not text:
            return []
        return TOKEN_RE.findall(text.lower())

    @classmethod
    def build(cls, texts, min_freq: int = 1, max_vocab: int | None = None) -> "Tokenizer":
        counts = Counter()
        for text in texts:
            counts.update(cls.tokenize(text))

        items = [
            (tok, freq)
            for tok, freq in counts.items()
            if freq >= min_freq and tok not in SPECIAL_TOKENS
        ]
        items.sort(key=lambda pair: (-pair[1], pair[0]))

        if max_vocab is not None:
            limit = max(0, max_vocab - len(SPECIAL_TOKENS))
            items = items[:limit]

        vocab = list(SPECIAL_TOKENS) + [tok for tok, _ in items]
        return cls(vocab)

    def __len__(self) -> int:
        return len(self.vocab)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [self.stoi.get(tok, UNK_ID) for tok in self.tokenize(text)]
        if add_bos:
            ids = [BOS_ID] + ids
        if add_eos:
            ids = ids + [EOS_ID]
        return ids

    def decode(self, ids, skip_special: bool = True) -> str:
        tokens = []
        for idx in ids:
            idx = int(idx)
            if idx < 0 or idx >= len(self.vocab):
                continue
            tok = self.vocab[idx]
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            tokens.append(tok)

        out = []
        for tok in tokens:
            if not out:
                out.append(tok)
            elif tok in PUNCT_NO_SPACE_BEFORE or out[-1] in PUNCT_NO_SPACE_AFTER:
                out[-1] += tok
            else:
                out.append(tok)
        return " ".join(out)

    def to_dict(self) -> dict:
        return {
            "type": "word_punct_v1",
            "special_tokens": list(SPECIAL_TOKENS),
            "vocab": self.vocab,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Tokenizer":
        return cls(data["vocab"])

