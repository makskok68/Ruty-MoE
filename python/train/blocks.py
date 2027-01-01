from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List
import numpy as np
from python.core.schema import EXPERTS_PER_BLOCK, NeuronMap
from python.train.expert import load_expert_checkpoint

BLOCK_FORMAT_V2 = "ruty-expert-block-v2"


def assemble_superblocks(
    expert_names: List[str],
    neuron_map: NeuronMap,
    vocab_size: int,
    hidden_dim: int,
    context_len: int,
    experts_dir: Path,
    blocks_output_dir: Path,
) -> Dict[str, np.ndarray]:
    """Собирает компактные суперблоки из чекпоинтов экспертов.

    Каждый блок сохраняется как каталог с .npy-файлами (E/W/b/P/local_ids/
    local_counts) + meta.json, чтобы его можно было читать через mmap и
    брать любого эксперта (slot) по отдельности, не загружая блок целиком.
    Веса хранятся только для локального vocab эксперта, с padding до
    max_local_vocab внутри блока.
    """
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
            checkpoint_path = experts_dir / f"expert_checkpoint_{expert_id:02d}.npz"
            exp = load_expert_checkpoint(checkpoint_path)
            experts.append(exp)
            print(f"  [assemble] Loaded expert {expert_id:02d} ({exp['name']})")

        L = max(1, max(len(exp["local_ids"]) for exp in experts))
        E = np.zeros((count, L, hidden_dim), dtype=np.float32)
        W = np.zeros((count, hidden_dim, L), dtype=np.float32)
        b = np.full((count, L), -1e4, dtype=np.float32)
        P = np.zeros((count, context_len, hidden_dim), dtype=np.float32)
        local_ids_arr = np.full((count, L), -1, dtype=np.int32)
        local_counts = np.zeros((count,), dtype=np.int32)

        slots_meta = []
        for slot, exp in enumerate(experts):
            ids = np.asarray(exp["local_ids"], dtype=np.int32)
            v = int(ids.shape[0])
            local_ids_arr[slot, :v] = ids
            local_counts[slot] = v
            E[slot, :v] = exp["E"]
            W[slot][:, :v] = exp["W"]
            b[slot, :v] = exp["b"]
            P[slot] = exp["P"]
            slots_meta.append({
                "slot": slot,
                "expert_id": start_id + slot,
                "name": exp["name"],
                "local_count": v,
            })

        meta = {
            "format": BLOCK_FORMAT_V2,
            "block_id": block_id,
            "block_name": block_name,
            "experts_per_block": epb,
            "count": count,
            "vocab_size": vocab_size,
            "hidden_dim": hidden_dim,
            "context_len": context_len,
            "max_local_vocab": L,
            "slots": slots_meta,
        }

        block_dir = Path(blocks_output_dir) / block_name
        block_dir.mkdir(parents=True, exist_ok=True)
        np.save(block_dir / "E.npy", E)
        np.save(block_dir / "W.npy", W)
        np.save(block_dir / "b.npy", b)
        np.save(block_dir / "P.npy", P)
        np.save(block_dir / "local_ids.npy", local_ids_arr)
        np.save(block_dir / "local_counts.npy", local_counts)
        (block_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        print(f"  [assemble] Saved superblock to {block_dir} (local_vocab={L})")

        packed[f"{block_name}_meta"] = np.array(json.dumps(meta, ensure_ascii=False))

    return packed
