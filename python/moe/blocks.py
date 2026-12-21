from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from python.core.schema import BLOCK_FORMAT, EXPERTS_PER_BLOCK, NeuronMap


def pack_superblocks_arrays(
    experts: List[dict],
    neuron_map: NeuronMap,
    vocab_size: int,
    hidden_dim: int,
    context_len: int,
) -> Dict[str, np.ndarray]:
    """Упаковывает экспертов в словари numpy-массивов по EXPERTS_PER_BLOCK на блок."""
    packed: Dict[str, np.ndarray] = {}
    epb = neuron_map.experts_per_block
    num_blocks = neuron_map.num_blocks()

    for block_id in range(num_blocks):
        block_name = f"expert_block_{block_id:02d}"
        start_id = block_id * epb
        end_id = min(start_id + epb, len(experts))
        count = end_id - start_id

        E = np.zeros((count, vocab_size, hidden_dim), dtype=np.float32)
        W = np.zeros((count, hidden_dim, vocab_size), dtype=np.float32)
        b = np.full((count, vocab_size), -1e4, dtype=np.float32)
        P = np.zeros((count, context_len, hidden_dim), dtype=np.float32)
        slots_meta = []

        for slot in range(count):
            exp = experts[start_id + slot]
            E[slot] = exp["E"]
            W[slot] = exp["W"]
            b[slot] = exp["b"]
            P[slot] = exp["P"]
            slots_meta.append(
                {
                    "slot": slot,
                    "expert_id": start_id + slot,
                    "name": exp["name"],
                }
            )

        meta = {
            "format": BLOCK_FORMAT,
            "block_id": block_id,
            "block_name": block_name,
            "experts_per_block": epb,
            "count": count,
            "vocab_size": vocab_size,
            "hidden_dim": hidden_dim,
            "context_len": context_len,
            "slots": slots_meta,
        }
        packed[f"{block_name}_meta"] = np.array(json.dumps(meta, ensure_ascii=False))
        packed[f"{block_name}_E"] = E
        packed[f"{block_name}_W"] = W
        packed[f"{block_name}_b"] = b
        packed[f"{block_name}_P"] = P

    return packed

class SuperBlockStore:
    """Ленивое чтение ТОЛЬКО нужных экспертов из блока, а не всего блока целиком."""

    def __init__(
        self,
        model_npz,
        neuron_map: NeuronMap,
        blocks_dir: Optional[Path] = None,
    ) -> None:
        self._npz = model_npz
        self._keys = set(model_npz.files)
        self.neuron_map = neuron_map
        self.blocks_dir = Path(blocks_dir) if blocks_dir is not None else None
        # Кэш: block_id -> {slot -> {"E": ..., "W": ..., "b": ..., "P": ...}}
        self._cache: Dict[int, Dict[int, Dict[str, np.ndarray]]] = {}

    def _load_expert_from_block(self, block_id: int, slot: int) -> Dict[str, np.ndarray]:
        """Загружает ТОЛЬКО нужного эксперта (slot) из блока, а не весь блок."""
        # Проверяем кэш
        if block_id in self._cache and slot in self._cache[block_id]:
            return self._cache[block_id][slot]

        block_name = f"expert_block_{block_id:02d}"
        e_key = f"{block_name}_E"
        
        if e_key in self._keys:
            # Читаем ТОЛЬКО нужный слот из массива
            # NumPy позволяет индексировать lazy-loaded массивы без загрузки всего
            expert_data = {
                "E": self._npz[f"{block_name}_E"][slot],  # Только slot, не весь массив
                "W": self._npz[f"{block_name}_W"][slot],
                "b": self._npz[f"{block_name}_b"][slot],
                "P": self._npz[f"{block_name}_P"][slot],
            }
        elif self.blocks_dir is not None:
            path = self.blocks_dir / f"{block_name}.npz"
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing block '{block_name}' inside model archive and at {path}"
                )
            with np.load(path, allow_pickle=False) as data:
                expert_data = {
                    "E": data["E"][slot],
                    "W": data["W"][slot],
                    "b": data["b"][slot],
                    "P": data["P"][slot],
                }
        else:
            raise KeyError(f"Missing block '{block_name}' inside model archive")

        # Кэшируем только этого эксперта
        if block_id not in self._cache:
            self._cache[block_id] = {}
        self._cache[block_id][slot] = expert_data
        
        return expert_data

    def predict_logits(self, expert_id: int, ctx_ids: List[int]) -> Tuple[np.ndarray, int, str]:
        addr = self.neuron_map.address(expert_id)
        block = self._load_expert_from_block(addr.block_id, addr.slot)

        E = block["E"]
        W = block["W"]
        b = block["b"]
        P = block["P"]

        ctx = np.asarray(ctx_ids, dtype=np.int64)
        # h = sum_c E[ctx[c]] * P[c]
        h = (E[ctx] * P).sum(axis=0)
        logits = h @ W + b
        return logits, addr.block_id, addr.block_name
