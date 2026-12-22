from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List
import numpy as np
from python.core.schema import (
    MODEL_FORMAT,
    MODEL_NAME,
    MODEL_VERSION,
    TOTAL_CONTEXT_LEN,
    USER_CONTEXT_LEN,
    RESP_CONTEXT_LEN,
    EXPERTS_PER_BLOCK,
    NeuronMap,
)
from python.core.dictionary import WORDS_PER_DICT_BLOCK, DictionaryMap, pack_dictionary_blocks
from python.moe.router import train_router
from python.train.block_assembler import assemble_superblocks


def build_final_model(
    expert_names: List[str],
    neuron_map: NeuronMap,
    vocab_size: int,
    hidden_dim: int,
    tokenizer_vocab: Dict[str, int],
    examples: List[dict],
    experts_dir: Path,
    blocks_experts_dir: Path,
    blocks_dict_dir: Path,
    model_path: Path,
) -> None:
    """Собирает финальную модель из готовых блоков."""
    print("\nAssembling superblocks from checkpoints...")
    block_arrays = assemble_superblocks(
        expert_names=expert_names,
        neuron_map=neuron_map,
        vocab_size=vocab_size,
        hidden_dim=hidden_dim,
        context_len=TOTAL_CONTEXT_LEN,
        experts_dir=experts_dir,
        blocks_experts_dir=blocks_experts_dir,
    )
    
    print("\nTraining router...")
    from python.core.tokenizer import Tokenizer
    tokenizer = Tokenizer()
    tokenizer.vocab = tokenizer_vocab
    router_W, router_b = train_router(
        examples=examples,
        tokenizer=tokenizer,
        expert_names=expert_names,
    )
    
    print("\nPacking dictionary blocks...")
    dict_arrays, dict_map = pack_dictionary_blocks(
        tokenizer_vocab,
        words_per_block=WORDS_PER_DICT_BLOCK,
    )
    
    for block_id in range(dict_map.num_blocks()):
        block_name = dict_map.block_name(block_id)
        block_path = blocks_dict_dir / f"{block_name}.npz"
        np.savez_compressed(block_path, words=dict_arrays[block_name])
        print(f"  [dict] Saved {block_path}")
    
    print("\nAssembling final moe_model.npz...")
    archive: Dict[str, np.ndarray] = {
        "router_W": router_W.astype(np.float32),
        "router_b": router_b.astype(np.float32),
    }
    archive.update(block_arrays)
    archive.update(dict_arrays)
    
    metadata = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "format": MODEL_FORMAT,
        "hidden_dim": hidden_dim,
        "context_len": TOTAL_CONTEXT_LEN,
        "user_context_len": USER_CONTEXT_LEN,
        "resp_context_len": RESP_CONTEXT_LEN,
        "vocab_size": vocab_size,
        "experts_per_block": EXPERTS_PER_BLOCK,
        "expert_names": expert_names,
        "neuron_map": neuron_map.to_dict(),
        "dictionary_map": dict_map.to_dict(),
    }
    
    archive["metadata_json"] = np.array(json.dumps(metadata, ensure_ascii=False))
    np.savez_compressed(model_path, **archive)
    
    size_mb = model_path.stat().st_size / (1024 * 1024)
    print(
        f"Saved {model_path} ({size_mb:.2f} MB) | "
        f"blocks={neuron_map.num_blocks()} (cap={EXPERTS_PER_BLOCK}/block) | "
        f"dict_blocks={dict_map.num_blocks()}"
    )
