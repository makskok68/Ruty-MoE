from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

WORDS_PER_DICT_BLOCK = 128


class DictionaryMap:
    def __init__(
        self,
        vocab_size: int,
        words_per_block: int = WORDS_PER_DICT_BLOCK,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.words_per_block = int(words_per_block)

    def num_blocks(self) -> int:
        if self.vocab_size <= 0:
            return 0
        return (self.vocab_size + self.words_per_block - 1) // self.words_per_block

    def block_name(self, block_id: int) -> str:
        return f"dictionary_block_{block_id:02d}"

    def to_dict(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "words_per_block": self.words_per_block,
            "num_blocks": self.num_blocks(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DictionaryMap":
        return cls(
            vocab_size=int(data["vocab_size"]),
            words_per_block=int(data.get("words_per_block", WORDS_PER_DICT_BLOCK)),
        )


def pack_dictionary_blocks(
    vocab: List[str],
    words_per_block: int = WORDS_PER_DICT_BLOCK,
) -> Tuple[Dict[str, np.ndarray], DictionaryMap]:
    """Режет словарь на numpy-блоки по words_per_block слов (без pickle)."""
    dict_map = DictionaryMap(vocab_size=len(vocab), words_per_block=words_per_block)
    arrays: Dict[str, np.ndarray] = {}

    for block_id in range(dict_map.num_blocks()):
        start = block_id * words_per_block
        end = min(start + words_per_block, len(vocab))
        chunk = vocab[start:end]
        arrays[dict_map.block_name(block_id)] = np.asarray(chunk, dtype=str)

    return arrays, dict_map


class DictionaryBlockStore:
    """Читает словарные блоки из одного moe_model.npz (с fallback на папку dictionary/)."""

    def __init__(
        self,
        model_npz,
        dict_map: DictionaryMap,
        dict_dir: Optional[Path] = None,
    ) -> None:
        self._npz = model_npz
        self._keys = set(model_npz.files)
        self.dict_map = dict_map
        self.dict_dir = Path(dict_dir) if dict_dir is not None else None
        self._cache: Dict[int, List[str]] = {}

    def _load_block(self, block_id: int) -> List[str]:
        if block_id in self._cache:
            return self._cache[block_id]

        name = self.dict_map.block_name(block_id)
        if name in self._keys:
            words = [str(w) for w in self._npz[name].tolist()]
        elif self.dict_dir is not None:
            path = self.dict_dir / f"{name}.npz"
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing dictionary block '{name}' inside model archive and at {path}"
                )
            with np.load(path, allow_pickle=False) as data:
                key = "words" if "words" in data.files else data.files[0]
                words = [str(w) for w in data[key].tolist()]
        else:
            raise KeyError(f"Missing dictionary block '{name}' inside model archive")

        self._cache[block_id] = words
        return words

    def load_all_words(self) -> List[str]:
        all_words: List[str] = []
        for block_id in range(self.dict_map.num_blocks()):
            all_words.extend(self._load_block(block_id))
        return all_words

