from __future__ import annotations
from pathlib import Path
from typing import Dict, List
import numpy as np
from python.core.schema import EXPERTS_PER_BLOCK, NeuronMap
from python.train.expert import load_expert_checkpoint


def _checkpoint_path(experts_dir: Path, expert_id: int) -> Path:
    binary_path = experts_dir / f"expert_checkpoint_{expert_id:02d}.ruty"
    if binary_path.exists():
        return binary_path
    return experts_dir / f"expert_checkpoint_{expert_id:02d}.npz"


def assemble_superblocks(
    expert_names: List[str],
    neuron_map: NeuronMap,
    hidden_dim: int,
    context_len: int,
    experts_dir: Path,
) -> Dict[str, np.ndarray]:
    """Упаковывает компактных экспертов в массивы суперблоков для единого файла модели."""
    epb = EXPERTS_PER_BLOCK
    num_blocks = neuron_map.num_blocks()
    packed: Dict[str, np.ndarray] = {}

    for block_id in range(num_blocks):
        block_name = f"expert_block_{block_id:02d}"
        start_id = block_id * epb
        end_id = min(start_id + epb, len(expert_names))
        count = end_id - start_id

        experts = []
        for slot in range(count):
            expert_id = start_id + slot
            exp = load_expert_checkpoint(_checkpoint_path(experts_dir, expert_id))
            experts.append(exp)
            print(f"  [assemble] Loaded expert {expert_id:02d} ({exp['name']})")

        L = max(1, max(len(exp["local_ids"]) for exp in experts))
        E = np.zeros((count, L, hidden_dim), dtype=np.float32)
        W = np.zeros((count, hidden_dim, L), dtype=np.float32)
        b = np.full((count, L), -1e4, dtype=np.float32)
        P = np.zeros((count, context_len, hidden_dim), dtype=np.float32)
        local_ids_arr = np.full((count, L), -1, dtype=np.int32)
        local_counts = np.zeros((count,), dtype=np.int32)

        for slot, exp in enumerate(experts):
            ids = np.asarray(exp["local_ids"], dtype=np.int32)
            v = int(ids.shape[0])
            local_ids_arr[slot, :v] = ids
            local_counts[slot] = v
            E[slot, :v] = exp["E"]
            W[slot][:, :v] = exp["W"]
            b[slot, :v] = exp["b"]
            P[slot] = exp["P"]

        packed[f"{block_name}_E"] = E
        packed[f"{block_name}_W"] = W
        packed[f"{block_name}_b"] = b
        packed[f"{block_name}_P"] = P
        packed[f"{block_name}_local_ids"] = local_ids_arr
        packed[f"{block_name}_local_counts"] = local_counts
        print(f"  [assemble] Packed {block_name}: count={count}, local_vocab={L}")

    return packed
