from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
from python.core.dictionary import WORDS_PER_DICT_BLOCK, DictionaryMap, pack_dictionary_blocks
from python.core.schema import (
    EXPERTS_PER_BLOCK,
    MODEL_FORMAT,
    MODEL_NAME,
    MODEL_VERSION,
    RESP_CONTEXT_LEN,
    TOTAL_CONTEXT_LEN,
    USER_CONTEXT_LEN,
    NeuronMap,
)
from python.core.tokenizer import Tokenizer
from python.data.loader import load_dataset
from python.moe.router import train_router
from python.train.data_utils import extract_prompt_response
from python.train.expert import train_single_expert
from python.train.blocks import assemble_superblocks

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "dataset"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "moe_model.npz"

EXPERTS_DIR = ARTIFACTS_DIR / "experts"
BLOCKS_DIR = ARTIFACTS_DIR / "blocks"
BLOCKS_EXPERTS_DIR = BLOCKS_DIR / "experts"
BLOCKS_DICT_DIR = BLOCKS_DIR / "dictionary"

MAX_VOCAB = 25600
MIN_FREQ = 1
HIDDEN_DIM = 128
BATCH_SIZE = 64
LR = 0.5


def _ensure_dirs() -> None:
    for d in (ARTIFACTS_DIR, EXPERTS_DIR, BLOCKS_EXPERTS_DIR, BLOCKS_DICT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _load_and_tokenize() -> tuple:
    """Загружает датасет и строит общий токенизатор."""
    print("Loading examples...")
    examples, expert_names = load_dataset(DATASET_DIR)

    all_texts: List[str] = []
    for ex in examples:
        prompt, response = extract_prompt_response(ex)
        if prompt:
            all_texts.append(prompt)
        if response:
            all_texts.append(response)

    tokenizer = Tokenizer()
    tokenizer.fit(all_texts, max_vocab=MAX_VOCAB, min_freq=MIN_FREQ)
    print(f"\nShared tokenizer vocab: {len(tokenizer.vocab)} (cap={MAX_VOCAB}, min_freq={MIN_FREQ})")
    return examples, expert_names, tokenizer


def _group_by_expert(examples: List[dict], expert_names: List[str]) -> Dict[str, List[dict]]:
    by_expert: Dict[str, List[dict]] = {name: [] for name in expert_names}
    for ex in examples:
        route = ex.get("route") or []
        if isinstance(route, str):
            route = [route]
        for r in route:
            if r in by_expert:
                by_expert[r].append(ex)
    return by_expert


def _save_final_model(
    expert_names: List[str],
    neuron_map: NeuronMap,
    vocab_size: int,
    block_arrays: Dict[str, np.ndarray],
    dict_arrays: Dict[str, np.ndarray],
    dict_map: DictionaryMap,
    router_W: np.ndarray,
    router_b: np.ndarray,
    tokenizer_state: dict,
) -> None:
    """Сохраняет финальный moe_model.npz."""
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
        "hidden_dim": HIDDEN_DIM,
        "context_len": TOTAL_CONTEXT_LEN,
        "user_context_len": USER_CONTEXT_LEN,
        "resp_context_len": RESP_CONTEXT_LEN,
        "vocab_size": vocab_size,
        "experts_per_block": EXPERTS_PER_BLOCK,
        "expert_names": expert_names,
        "neuron_map": neuron_map.to_dict(),
        "dictionary_map": dict_map.to_dict(),
        "tokenizer": tokenizer_state,
    }
    archive["metadata_json"] = np.array(json.dumps(metadata, ensure_ascii=False))
    np.savez_compressed(MODEL_PATH, **archive)

    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(
        f"Saved {MODEL_PATH} ({size_mb:.2f} MB) | "
        f"blocks={neuron_map.num_blocks()} (cap={EXPERTS_PER_BLOCK}/block) | "
        f"dict_blocks={dict_map.num_blocks()}"
    )


def run_training() -> None:
    """Полный цикл: обучение экспертов -> сборка блоков -> роутер -> финальная модель."""
    t_total = time.perf_counter()
    _ensure_dirs()

    examples, expert_names, tokenizer = _load_and_tokenize()
    vocab_size = len(tokenizer.vocab)

    epochs = 40 if len(examples) > 2000 else 230
    repeats = 1 if len(examples) > 2000 else 2

    print(
        f"Hyperparams: D={HIDDEN_DIM}, USER_CTX={USER_CONTEXT_LEN}, "
        f"RESP_CTX={RESP_CONTEXT_LEN}, EPOCHS={epochs}, REPEATS={repeats}, "
        f"LR={LR}, BATCH_SIZE={BATCH_SIZE}, EXPERTS_PER_BLOCK={EXPERTS_PER_BLOCK}"
    )

    neuron_map = NeuronMap(expert_names, experts_per_block=EXPERTS_PER_BLOCK)
    by_expert = _group_by_expert(examples, expert_names)

    print("\nTraining experts...")
    for expert_id, name in enumerate(expert_names):
        checkpoint_path = EXPERTS_DIR / f"expert_checkpoint_{expert_id:02d}.npz"
        train_single_expert(
            expert_id=expert_id,
            name=name,
            examples=by_expert[name],
            tokenizer=tokenizer,
            vocab_size=vocab_size,
            hidden_dim=HIDDEN_DIM,
            user_ctx_len=USER_CONTEXT_LEN,
            resp_ctx_len=RESP_CONTEXT_LEN,
            epochs=epochs,
            repeats=repeats,
            lr=LR,
            batch_size=BATCH_SIZE,
            checkpoint_path=checkpoint_path,
        )
        addr = neuron_map.address(expert_id)
        print(f"  -> mapped to {addr.block_name}[slot={addr.slot}]")

    print("\nAssembling superblocks from checkpoints...")
    block_arrays = assemble_superblocks(
        expert_names=expert_names,
        neuron_map=neuron_map,
        vocab_size=vocab_size,
        hidden_dim=HIDDEN_DIM,
        context_len=TOTAL_CONTEXT_LEN,
        experts_dir=EXPERTS_DIR,
        blocks_output_dir=BLOCKS_DIR,
    )

    print("\nTraining router...")
    router_W, router_b = train_router(
        examples=examples,
        tokenizer=tokenizer,
        expert_names=expert_names,
    )

    print("\nPacking dictionary blocks...")
    dict_arrays, dict_map = pack_dictionary_blocks(
        tokenizer.vocab,
        words_per_block=WORDS_PER_DICT_BLOCK,
    )
    for block_id in range(dict_map.num_blocks()):
        block_name = dict_map.block_name(block_id)
        block_path = BLOCKS_DICT_DIR / f"{block_name}.npz"
        np.savez_compressed(block_path, words=dict_arrays[block_name])
        print(f"  [dict] Saved {block_path}")

    print("\nAssembling final moe_model.npz...")
    _save_final_model(
        expert_names=expert_names,
        neuron_map=neuron_map,
        vocab_size=vocab_size,
        block_arrays=block_arrays,
        dict_arrays=dict_arrays,
        dict_map=dict_map,
        router_W=router_W,
        router_b=router_b,
        tokenizer_state=tokenizer.get_state(),
    )
    print(f"Total training time: {time.perf_counter() - t_total:.2f}s")


def train_router_only() -> None:
    """API: обучает только роутер на готовых данных."""
    _ensure_dirs()
    examples, expert_names, tokenizer = _load_and_tokenize()

    print("Training router...")
    router_W, router_b = train_router(
        examples=examples,
        tokenizer=tokenizer,
        expert_names=expert_names,
    )

    router_path = ARTIFACTS_DIR / "router.npz"
    np.savez_compressed(router_path, router_W=router_W, router_b=router_b)
    print(f"Saved router to {router_path}")


def build_model_from_checkpoints() -> None:
    """API: собирает финальную модель из уже обученных чекпоинтов экспертов."""
    _ensure_dirs()
    examples, expert_names, tokenizer = _load_and_tokenize()
    vocab_size = len(tokenizer.vocab)

    neuron_map = NeuronMap(expert_names, experts_per_block=EXPERTS_PER_BLOCK)

    print("\nAssembling superblocks from checkpoints...")
    block_arrays = assemble_superblocks(
        expert_names=expert_names,
        neuron_map=neuron_map,
        vocab_size=vocab_size,
        hidden_dim=HIDDEN_DIM,
        context_len=TOTAL_CONTEXT_LEN,
        experts_dir=EXPERTS_DIR,
        blocks_output_dir=BLOCKS_DIR,
    )

    print("\nTraining router...")
    router_W, router_b = train_router(
        examples=examples,
        tokenizer=tokenizer,
        expert_names=expert_names,
    )

    print("\nPacking dictionary blocks...")
    dict_arrays, dict_map = pack_dictionary_blocks(
        tokenizer.vocab,
        words_per_block=WORDS_PER_DICT_BLOCK,
    )
    for block_id in range(dict_map.num_blocks()):
        block_name = dict_map.block_name(block_id)
        block_path = BLOCKS_DICT_DIR / f"{block_name}.npz"
        np.savez_compressed(block_path, words=dict_arrays[block_name])
        print(f"  [dict] Saved {block_path}")

    print("\nAssembling final moe_model.npz...")
    _save_final_model(
        expert_names=expert_names,
        neuron_map=neuron_map,
        vocab_size=vocab_size,
        block_arrays=block_arrays,
        dict_arrays=dict_arrays,
        dict_map=dict_map,
        router_W=router_W,
        router_b=router_b,
        tokenizer_state=tokenizer.get_state(),
    )
