from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List
import numpy as np
from python.core.schema import BLOCK_FORMAT, EXPERTS_PER_BLOCK, NeuronMap
from python.train.expert_trainer import load_expert_checkpoint


def assemble_superblocks(
    expert_names: List[str],
    neuron_map: NeuronMap,
    vocab_size: int,
    hidden_dim: int,
    context_len: int,
    experts_dir: Path,
    blocks_experts_dir: Path,
) -> Dict[str, np.ndarray]:
    """Собирает суперблоки из индивидуальных чекпоинтов экспертов."""
    epb = EXPERTS_PER_BLOCK
    num_blocks = neuron_map.num_blocks()
    packed: Dict[str, np.ndarray] = {}
    
    for block_id in range(num_blocks):
        block_name = f"expert_block_{block_id:02d}"
        start_id = block_id * epb
        end_id = min(start_id + epb, len(expert_names))
        count = end_id - start_id
        
        E = np.zeros((count, vocab_size, hidden_dim), dtype=np.float32)
        W = np.zeros((count, hidden_dim, vocab_size), dtype=np.float32)
        b = np.full((count, vocab_size), -1e4, dtype=np.float32)
        P = np.zeros((count, context_len, hidden_dim), dtype=np.float32)
        
        slots_meta = []
        
        for slot in range(count):
            expert_id = start_id + slot
            checkpoint_path = experts_dir / f"expert_checkpoint_{expert_id:02d}.npz"
            exp = load_expert_checkpoint(checkpoint_path)
            
            E[slot] = exp["E"]
            W[slot] = exp["W"]
            b[slot] = exp["b"]
            P[slot] = exp["P"]
            
            slots_meta.append({
                "slot": slot,
                "expert_id": expert_id,
                "name": exp["name"],
            })
            print(f"  [assemble] Loaded expert {expert_id:02d} ({exp['name']})")
        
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
        
        block_path = blocks_experts_dir / f"{block_name}.npz"
        np.savez_compressed(block_path, **{k: v for k, v in packed.items() if k.startswith(block_name)})
        print(f"  [assemble] Saved superblock to {block_path}")
    
    return packed
