import json
from pathlib import Path

import numpy as np

from python.core.schema import BLOCK_FORMAT, EXPERTS_PER_BLOCK, NeuronMap


def save_superblocks(
    blocks_dir: str | Path,
    experts: list[dict],
    neuron_map: NeuronMap,
    vocab_size: int,
    d: int,
    context_len: int = 3,
) -> list[Path]:
    """Пакует раздельно обученных экспертов (с позиционными весами P) в expert_block_XX.npz."""
    blocks_dir = Path(blocks_dir)
    blocks_dir.mkdir(parents=True, exist_ok=True)

    expert_by_id = {e["id"]: e for e in experts}
    saved_paths = []

    for block_name, entries in neuron_map.groups_by_block().items():
        k = len(entries)
        if k > EXPERTS_PER_BLOCK:
            raise ValueError(f"{block_name} exceeds {EXPERTS_PER_BLOCK} experts ({k})")

        E_block = np.zeros((k, vocab_size, d), dtype=np.float32)
        W_block = np.zeros((k, vocab_size, d), dtype=np.float32)
        b_block = np.zeros((k, vocab_size), dtype=np.float32)
        P_block = np.ones((k, context_len, d), dtype=np.float32)
        slot_to_row = {}

        for row, entry in enumerate(entries):
            exp = expert_by_id[entry["id"]]
            E_block[row] = exp["E"]
            W_block[row] = exp["W"]
            b_block[row] = exp["b"]
            if "P" in exp:
                P_block[row] = exp["P"]
            slot_to_row[str(entry["slot"])] = row

        metadata = {
            "format": BLOCK_FORMAT,
            "block_name": block_name,
            "count": k,
            "vocab_size": int(vocab_size),
            "d": int(d),
            "context_len": int(context_len),
            "slot_to_row": slot_to_row,
            "experts": entries,
        }

        out_path = blocks_dir / f"{block_name}.npz"
        np.savez_compressed(
            out_path,
            metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
            E=E_block,
            W=W_block,
            b=b_block,
            P=P_block,
        )
        saved_paths.append(out_path)

    return saved_paths


class SuperBlockStore:
    """Lazy-loader и векторизованный движок вычислений поверх expert_block_XX.npz."""

    def __init__(self, blocks_dir: str | Path, neuron_map: NeuronMap):
        self.blocks_dir = Path(blocks_dir)
        self.neuron_map = neuron_map
        self._cache: dict[str, dict] = {}

    def _load_block(self, block_name: str) -> dict:
        if block_name in self._cache:
            return self._cache[block_name]

        path = self.blocks_dir / f"{block_name}.npz"
        if not path.exists():
            raise FileNotFoundError(f"SuperBlock not found: {path}")

        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata_json"].item()))
            context_len = int(meta.get("context_len", 1))
            if "P" in archive:
                P = np.array(archive["P"], dtype=np.float32)
            else:
                P = np.ones((meta["count"], context_len, meta["d"]), dtype=np.float32)

            block = {
                "meta": meta,
                "context_len": context_len,
                "slot_to_row": {int(k): int(v) for k, v in meta["slot_to_row"].items()},
                "E": np.array(archive["E"], dtype=np.float32),
                "W": np.array(archive["W"], dtype=np.float32),
                "b": np.array(archive["b"], dtype=np.float32),
                "P": P,
            }

        self._cache[block_name] = block
        return block

    def context_len_for(self, expert_id: int) -> int:
        entry = self.neuron_map.by_id(int(expert_id))
        if entry is None:
            return 1
        return self._load_block(entry["block_name"])["context_len"]

    def next_token_probs(
        self,
        active_ids: np.ndarray,
        active_weights: np.ndarray,
        context_ids: list[int] | np.ndarray,
    ) -> np.ndarray:
        """Считает смешанное распределение следующего слова по окну до 3 токенов."""
        ctx_full = np.asarray(context_ids, dtype=np.int32)
        grouped: dict[str, tuple[list[int], list[float]]] = {}
        vocab_size = None

        for eid, weight in zip(active_ids, active_weights):
            entry = self.neuron_map.by_id(int(eid))
            if entry is None or weight <= 0.0:
                continue
            vocab_size = entry["vocab_size"]
            rows, ws = grouped.setdefault(entry["block_name"], ([], []))
            rows.append(entry["slot"])
            ws.append(float(weight))

        if vocab_size is None:
            raise ValueError("No valid active experts found for current message")

        total_probs = np.zeros(vocab_size, dtype=np.float64)

        for block_name, (slots, weights) in grouped.items():
            block = self._load_block(block_name)
            row_idx = np.array([block["slot_to_row"][s] for s in slots], dtype=np.int32)
            w = np.asarray(weights, dtype=np.float64)
            c_len = block["context_len"]
            ctx = ctx_full[-c_len:]

            # Векторизованный контекст: (m, C, D) * (m, C, D) -> сумма по C -> (m, D)
            emb = block["E"][row_idx][:, ctx, :]
            pos_w = block["P"][row_idx]
            x = np.sum(emb * pos_w, axis=1)

            logits = np.einsum("mvd,md->mv", block["W"][row_idx], x) + block["b"][row_idx]
            logits = logits.astype(np.float64)
            logits -= logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)

            total_probs += w @ probs

        total = total_probs.sum()
        if total <= 0:
            return np.full(vocab_size, 1.0 / vocab_size, dtype=np.float64)
        return total_probs / total

