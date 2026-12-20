from __future__ import annotations

import re
from collections import Counter
from typing import Dict, Iterable, List

SPECIAL_TOKENS = ["<unk>", "<bos>", "<eos>"]
UNK_ID = 0
BOS_ID = 1
EOS_ID = 2

_TOKEN_RE = re.compile(r"[a-zа-яёіїєґ0-9]+(?:[-'][a-zа-яёіїєґ0-9]+)*|[^\s\w]", re.IGNORECASE)


def tokenize(text: str) -> List[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(str(text or ""))]


class Tokenizer:
    def __init__(self, vocab: List[str] | None = None) -> None:
        self.vocab: List[str] = list(SPECIAL_TOKENS)
        self.token_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.vocab)}
        if vocab is not None:
            self.set_vocab(vocab)

    def fit(
        self,
        texts: Iterable[str],
        max_vocab: int = 6000,
        min_freq: int = 1,
    ) -> "Tokenizer":
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(tokenize(text))

        limit = max(0, int(max_vocab) - len(SPECIAL_TOKENS))
        words = [
            tok
            for tok, freq in counter.most_common()
            if freq >= min_freq and tok not in SPECIAL_TOKENS
        ][:limit]

        self.set_vocab(list(SPECIAL_TOKENS) + words)
        return self

    def set_vocab(self, vocab: List[str]) -> None:
        self.vocab = list(vocab)
        self.token_to_id = {tok: idx for idx, tok in enumerate(self.vocab)}

    def encode(self, text: str) -> List[int]:
        return [self.token_to_id.get(tok, UNK_ID) for tok in tokenize(text)]

    def decode(self, ids: Iterable[int]) -> str:
        tokens: List[str] = []
        for idx in ids:
            i = int(idx)
            if i == EOS_ID:
                break
            if i in (BOS_ID, UNK_ID):
                continue
            if 0 <= i < len(self.vocab):
                tokens.append(self.vocab[i])

        if not tokens:
            return ""

        out: List[str] = []
        for tok in tokens:
            if tok in ".,!?;:%)" and out:
                out[-1] = out[-1] + tok
            elif tok == "(" or (out and out[-1] == "("):
                out.append(tok)
            else:
                out.append(tok)

        text = " ".join(out)
        text = text.replace("( ", "(").replace(" )", ")")
        return text

