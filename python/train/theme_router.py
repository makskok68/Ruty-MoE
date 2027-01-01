from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from python.core.tokenizer import Tokenizer
from python.data.themes import ThemeBlockSpec, expert_block_map, main_router_examples
from python.moe.router import train_router


def train_main_router(
    examples: List[dict],
    tokenizer: Tokenizer,
    theme_blocks: List[ThemeBlockSpec],
    epochs: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    block_names = [spec.name for spec in theme_blocks]
    expert_to_block = expert_block_map(theme_blocks)
    block_examples = main_router_examples(examples, expert_to_block)
    return train_router(
        examples=block_examples,
        tokenizer=tokenizer,
        expert_names=block_names,
        epochs=epochs,
    )


def train_theme_routers(
    examples: List[dict],
    tokenizer: Tokenizer,
    theme_blocks: List[ThemeBlockSpec],
    vocab_size: int,
    epochs: int = 512,
) -> Dict[str, np.ndarray]:
    arrays: Dict[str, np.ndarray] = {}

    for spec in theme_blocks:
        for router_id, router_experts in enumerate(spec.routers):
            W_key = f"theme_router_{spec.name}_{router_id}_W"
            b_key = f"theme_router_{spec.name}_{router_id}_b"

            if len(router_experts) <= 1:
                W = np.zeros((vocab_size, len(router_experts)), dtype=np.float32)
                b = np.zeros((len(router_experts),), dtype=np.float32)
            else:
                router_example_list = [
                    example
                    for example in examples
                    if set(router_experts).intersection(example.get("route") or [])
                ]
                W, b = train_router(
                    examples=router_example_list,
                    tokenizer=tokenizer,
                    expert_names=list(router_experts),
                    epochs=epochs,
                )

            arrays[W_key] = W.astype(np.float32)
            arrays[b_key] = b.astype(np.float32)

    return arrays
