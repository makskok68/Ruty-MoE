from __future__ import annotations

import heapq
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple

SPECIAL_TOKENS = ["<unk>", "<bos>", "<eos>"]
UNK_ID = 0
BOS_ID = 1
EOS_ID = 2

SPACE_TOKEN = " "

# BPE pre-tokenization: whitespace runs, words (with internal - or '), or a single symbol.
_PRE_TOKEN_RE = re.compile(r"\s+|\w+(?:[-']\w+)*|[^\s\w]", re.UNICODE)

# Legacy word-level tokenization (used only to read old artifacts).
_LEGACY_TOKEN_RE = re.compile(r"[a-zа-яёіїєґ0-9]+(?:[-'][a-zа-яёіїєґ0-9]+)*|[^\s\w]", re.IGNORECASE)


def _pre_tokenize(text: str) -> List[str]:
    return _PRE_TOKEN_RE.findall(str(text or "").lower())


def _legacy_tokenize(text: str) -> List[str]:
    return [tok.lower() for tok in _LEGACY_TOKEN_RE.findall(str(text or ""))]


def tokenize(text: str) -> List[str]:
    return _legacy_tokenize(text)


def _pairs_of(symbols: List[str]) -> List[Tuple[str, str]]:
    return [(symbols[i], symbols[i + 1]) for i in range(len(symbols) - 1)]


class Tokenizer:
    """BPE tokenizer with a legacy word-level fallback for old artifacts."""

    def __init__(self, vocab: List[str] | None = None) -> None:
        self.vocab: List[str] = list(SPECIAL_TOKENS)
        self.token_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.vocab)}
        self.merges: List[Tuple[str, str]] = []
        self.merge_ranks: Dict[Tuple[str, str], int] = {}
        self.mode: str = "legacy"
        if vocab is not None:
            self.set_vocab(vocab)

    # --- training ---------------------------------------------------------

    def fit(
        self,
        texts: Iterable[str],
        max_vocab: int = 6000,
        min_freq: int = 1,
    ) -> "Tokenizer":
        counter: Counter[str] = Counter()
        for text in texts:
            for tok in _pre_tokenize(text):
                if tok.isspace():
                    continue
                counter[tok] += 1

        base_chars = {SPACE_TOKEN}
        for tok in counter:
            base_chars.update(tok)
        base_tokens = sorted(base_chars)

        vocab = list(SPECIAL_TOKENS) + base_tokens
        token_set = set(vocab)
        max_merges = max(0, int(max_vocab) - len(vocab))

        words = list(counter.keys())
        word_freq = counter
        symbols: Dict[str, List[str]] = {w: list(w) for w in words}

        pair_counts: Dict[Tuple[str, str], int] = {}
        pair_to_words: Dict[Tuple[str, str], set] = {}
        for i, w in enumerate(words):
            f = word_freq[w]
            for p in _pairs_of(symbols[w]):
                pair_counts[p] = pair_counts.get(p, 0) + f
                pair_to_words.setdefault(p, set()).add(i)

        heap: List[Tuple[int, str, str]] = [(-c, p[0], p[1]) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        merges: List[Tuple[str, str]] = []
        while len(merges) < max_merges and heap:
            while heap:
                negc, a, b = heap[0]
                if pair_counts.get((a, b)) == -negc:
                    break
                heapq.heappop(heap)
            else:
                break

            cnt = pair_counts[(a, b)]
            if cnt < min_freq:
                break
            heapq.heappop(heap)

            pair = (a, b)
            new_token = a + b
            merges.append(pair)
            if new_token not in token_set:
                token_set.add(new_token)
                vocab.append(new_token)

            affected = list(pair_to_words.get(pair, ()))
            for wi in affected:
                w = words[wi]
                f = word_freq[w]
                old_syms = symbols[w]
                old_pairs = _pairs_of(old_syms)
                for op in old_pairs:
                    pair_counts[op] -= f

                new_syms: List[str] = []
                i = 0
                while i < len(old_syms):
                    if i + 1 < len(old_syms) and old_syms[i] == a and old_syms[i + 1] == b:
                        new_syms.append(new_token)
                        i += 2
                    else:
                        new_syms.append(old_syms[i])
                        i += 1
                symbols[w] = new_syms
                new_pairs = _pairs_of(new_syms)
                for np_ in new_pairs:
                    pair_counts[np_] = pair_counts.get(np_, 0) + f

                for op in set(old_pairs):
                    s = pair_to_words.get(op)
                    if s is not None:
                        s.discard(wi)
                for np_ in set(new_pairs):
                    pair_to_words.setdefault(np_, set()).add(wi)

                for op in set(old_pairs):
                    c = pair_counts.get(op, 0)
                    if c > 0:
                        heapq.heappush(heap, (-c, op[0], op[1]))
                for np_ in set(new_pairs):
                    c = pair_counts[np_]
                    heapq.heappush(heap, (-c, np_[0], np_[1]))

        self.vocab = vocab
        self.token_to_id = {t: i for i, t in enumerate(self.vocab)}
        self.merges = merges
        self.merge_ranks = {p: i for i, p in enumerate(merges)}
        self.mode = "bpe"
        return self

    # --- state ------------------------------------------------------------

    def get_state(self) -> dict:
        return {
            "mode": self.mode,
            "vocab": list(self.vocab),
            "merges": [[a, b] for a, b in self.merges],
        }

    @classmethod
    def from_state(cls, state: dict) -> "Tokenizer":
        tok = cls()
        tok.vocab = [str(t) for t in state["vocab"]]
        tok.token_to_id = {t: i for i, t in enumerate(tok.vocab)}
        tok.merges = [(str(a), str(b)) for a, b in state.get("merges", [])]
        tok.merge_ranks = {p: i for i, p in enumerate(tok.merges)}
        tok.mode = str(state.get("mode", "bpe"))
        return tok

    def set_vocab(self, vocab: List[str]) -> None:
        # Legacy path: only a flat vocabulary, no merge rules.
        self.vocab = list(vocab)
        self.token_to_id = {tok: idx for idx, tok in enumerate(self.vocab)}
        self.merges = []
        self.merge_ranks = {}
        self.mode = "legacy"

    # --- encoding ---------------------------------------------------------

    def _bpe_encode_word(self, word: str) -> List[int]:
        if any(ch not in self.token_to_id for ch in word):
            return [UNK_ID]
        symbols = list(word)
        while len(symbols) > 1:
            best_rank: Optional[int] = None
            best_pair: Optional[Tuple[str, str]] = None
            for i in range(len(symbols) - 1):
                rank = self.merge_ranks.get((symbols[i], symbols[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = (symbols[i], symbols[i + 1])
            if best_pair is None:
                break
            a, b = best_pair
            merged: List[str] = []
            i = 0
            while i < len(symbols):
                if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged

        ids: List[int] = []
        for s in symbols:
            idx = self.token_to_id.get(s)
            if idx is None:
                return [UNK_ID]
            ids.append(idx)
        return ids

    def encode(self, text: str) -> List[int]:
        if self.mode == "bpe":
            ids: List[int] = []
            for tok in _pre_tokenize(text):
                if tok.isspace():
                    sp = self.token_to_id.get(SPACE_TOKEN)
                    if sp is not None:
                        ids.append(sp)
                else:
                    ids.extend(self._bpe_encode_word(tok))
            return ids
        return [self.token_to_id.get(tok, UNK_ID) for tok in _legacy_tokenize(text)]

    # --- decoding ---------------------------------------------------------

    def decode(self, ids: Iterable[int]) -> str:
        if self.mode == "bpe":
            parts: List[str] = []
            for idx in ids:
                i = int(idx)
                if i == EOS_ID:
                    break
                if i in (BOS_ID, UNK_ID):
                    continue
                if 0 <= i < len(self.vocab):
                    parts.append(self.vocab[i])
            return "".join(parts)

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
