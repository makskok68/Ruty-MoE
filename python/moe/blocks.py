from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from python.core.schema import NeuronMap


class SuperBlockStore:
    """Ленивое чтение экспертов из блоков.

    Компактные блоки могут лежать в едином бинарном файле модели или в
    каталоге .npy-файлов; оба варианта читаются через mmap и отдают view
    нужного slot. Старые dense-блоки внутри moe_model.npz поддерживаются.
    """

    def __init__(
        self,
        model_npz,
        neuron_map: NeuronMap,
        blocks_dir: Optional[Path] = None,
        vocab_size: Optional[int] = None,
    ) -> None:
        self._npz = model_npz
        self._keys = set(model_npz.files)
        self.neuron_map = neuron_map
        self.blocks_dir = Path(blocks_dir) if blocks_dir is not None else None
        self._block_mm: Dict[int, Dict[str, np.ndarray]] = {}
        # Кэш: block_id -> {slot -> expert arrays}
        self._cache: Dict[int, Dict[int, Dict[str, np.ndarray]]] = {}

        if vocab_size is not None:
            self.vocab_size = int(vocab_size)
        elif "metadata_json" in self._keys:
            meta = json.loads(str(self._npz["metadata_json"].item()))
            self.vocab_size = int(meta.get("vocab_size", 0))
        elif hasattr(self._npz, "metadata"):
            self.vocab_size = int(self._npz.metadata.get("vocab_size", 0))
        else:
            self.vocab_size = None

    def _load_block_mm(self, block_id: int, block_name: str) -> Optional[Dict[str, np.ndarray]]:
        if block_id in self._block_mm:
            return self._block_mm[block_id]

        names = ("E", "W", "b", "P", "local_ids", "local_counts")
        mm: Optional[Dict[str, np.ndarray]] = None

        if self.blocks_dir is not None:
            block_dir = self.blocks_dir / block_name
            if block_dir.is_dir() and all((block_dir / f"{name}.npy").exists() for name in names):
                mm = {name: np.load(block_dir / f"{name}.npy", mmap_mode="r") for name in names}

        if mm is None and all(f"{block_name}_{name}" in self._keys for name in names):
            mm = {name: self._npz[f"{block_name}_{name}"] for name in names}

        if mm is None:
            return None

        self._block_mm[block_id] = mm
        if self.vocab_size is None:
            if hasattr(self._npz, "metadata"):
                self.vocab_size = int(self._npz.metadata.get("vocab_size", 0))
            elif self.blocks_dir is not None:
                meta_path = self.blocks_dir / block_name / "meta.json"
                if meta_path.exists():
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    self.vocab_size = int(meta["vocab_size"])
        return mm

    def _load_expert_from_block(self, block_id: int, slot: int) -> Dict[str, np.ndarray]:
        """Возвращает ТОЛЬКО нужного эксперта (slot), через mmap view."""
        if block_id in self._cache and slot in self._cache[block_id]:
            return self._cache[block_id][slot]

        block_name = f"expert_block_{block_id:02d}"
        mm = self._load_block_mm(block_id, block_name)
        if mm is not None:
            v = int(mm["local_counts"][slot])
            expert_data = {
                "E": mm["E"][slot][:v],
                "W": mm["W"][slot][:, :v],
                "b": mm["b"][slot][:v],
                "P": mm["P"][slot],
                "local_ids": mm["local_ids"][slot][:v],
            }
        elif f"{block_name}_E" in self._keys:
            expert_data = {
                "E": self._npz[f"{block_name}_E"][slot],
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

        if "local_ids" not in block:
            # Dense legacy block: полновocabные веса.
            h = (E[ctx] * P).sum(axis=0)
            logits = h @ W + b
            return logits, addr.block_id, addr.block_name

        # Компактный блок: веса только для локального vocab эксперта.
        local_ids = np.asarray(block["local_ids"])
        v = int(local_ids.shape[0])
        vocab_size = int(self.vocab_size or 0)
        full = np.full(vocab_size, -1e4, dtype=np.float32)
        if v == 0 or vocab_size <= 0:
            return full, addr.block_id, addr.block_name

        pos = np.searchsorted(local_ids, ctx)
        pos_clip = np.clip(pos, 0, v - 1)
        found = (pos < v) & (local_ids[pos_clip] == ctx)

        hidden_dim = E.shape[1]
        emb = np.zeros((ctx.shape[0], hidden_dim), dtype=np.float32)
        if np.any(found):
            emb[found] = E[pos_clip[found]]

        h = (emb * P).sum(axis=0)
        logits_local = h @ W + b
        full[local_ids] = logits_local
        return full, addr.block_id, addr.block_name
