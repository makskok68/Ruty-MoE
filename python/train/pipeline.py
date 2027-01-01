from __future__ import annotations
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
from python.core.binary import save_binary
from python.core.dictionary import DictionaryMap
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
from python.data.themes import ThemeBlockSpec, build_theme_blocks
from python.train.data_utils import extract_prompt_response
from python.train.expert import train_single_expert
from python.train.blocks import assemble_superblocks
from python.train.theme_router import train_main_router, train_theme_routers

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "dataset"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "moe_model.ruty"

EXPERTS_DIR = ARTIFACTS_DIR / "experts"

MAX_VOCAB = 25600
MIN_FREQ = 1
HIDDEN_DIM = 128
BATCH_SIZE = 64
LR = 0.5


def _ensure_dirs() -> None:
    for d in (ARTIFACTS_DIR, EXPERTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _load_and_tokenize() -> tuple:
    """Загружает датасет и строит общий токенизатор."""
    print("Loading examples...")
    bundle = load_dataset(DATASET_DIR)
    examples = bundle.examples
    expert_names = bundle.expert_names
    print(f"Themes: {len(bundle.themes)} | experts: {len(expert_names)}")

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
    return examples, expert_names, tokenizer, bundle.themes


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
    dict_map: DictionaryMap,
    router_W: np.ndarray,
    router_b: np.ndarray,
    tokenizer_state: dict,
    themes: Dict[str, List[str]] | None = None,
    theme_blocks: List[ThemeBlockSpec] | None = None,
    theme_router_arrays: Dict[str, np.ndarray] | None = None,
) -> None:
    """Сохраняет финальную модель в единый moe_model.ruty."""
    arrays: Dict[str, np.ndarray] = {
        "router_W": router_W.astype(np.float32),
        "router_b": router_b.astype(np.float32),
    }
    arrays.update(block_arrays)
    if theme_router_arrays:
        arrays.update(theme_router_arrays)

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
    if themes is not None:
        metadata["themes"] = themes
    if theme_blocks is not None:
        metadata["theme_blocks"] = [spec.to_dict() for spec in theme_blocks]
    save_binary(MODEL_PATH, arrays, metadata)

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

    examples, expert_names, tokenizer, themes = _load_and_tokenize()
    vocab_size = len(tokenizer.vocab)
    theme_blocks = build_theme_blocks(themes)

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
        checkpoint_path = EXPERTS_DIR / f"expert_checkpoint_{expert_id:02d}.ruty"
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
        hidden_dim=HIDDEN_DIM,
        context_len=TOTAL_CONTEXT_LEN,
        experts_dir=EXPERTS_DIR,
    )

    print("\nTraining main router...")
    router_W, router_b = train_main_router(
        examples=examples,
        tokenizer=tokenizer,
        theme_blocks=theme_blocks,
    )
    print("\nTraining theme routers...")
    theme_router_arrays = train_theme_routers(
        examples=examples,
        tokenizer=tokenizer,
        theme_blocks=theme_blocks,
        vocab_size=vocab_size,
    )

    dict_map = DictionaryMap(vocab_size=vocab_size)

    print("\nAssembling final moe_model.ruty...")
    _save_final_model(
        expert_names=expert_names,
        neuron_map=neuron_map,
        vocab_size=vocab_size,
        block_arrays=block_arrays,
        dict_map=dict_map,
        router_W=router_W,
        router_b=router_b,
        tokenizer_state=tokenizer.get_state(),
        themes=themes,
        theme_blocks=theme_blocks,
        theme_router_arrays=theme_router_arrays,
    )
    print(f"Total training time: {time.perf_counter() - t_total:.2f}s")


def train_router_only() -> None:
    """API: обучает только главный роутер по Theme Blocks."""
    _ensure_dirs()
    examples, expert_names, tokenizer, themes = _load_and_tokenize()
    theme_blocks = build_theme_blocks(themes)

    print("Training main router...")
    router_W, router_b = train_main_router(
        examples=examples,
        tokenizer=tokenizer,
        theme_blocks=theme_blocks,
    )

    router_path = ARTIFACTS_DIR / "router.ruty"
    save_binary(
        router_path,
        {
            "router_W": router_W.astype(np.float32),
            "router_b": router_b.astype(np.float32),
        },
        {
            "vocab_size": len(tokenizer.vocab),
            "expert_names": expert_names,
            "theme_blocks": [spec.to_dict() for spec in theme_blocks],
        },
    )
    print(f"Saved router to {router_path}")


def build_model_from_checkpoints() -> None:
    """API: собирает финальную модель из уже обученных чекпоинтов экспертов."""
    _ensure_dirs()
    examples, expert_names, tokenizer, themes = _load_and_tokenize()
    vocab_size = len(tokenizer.vocab)
    theme_blocks = build_theme_blocks(themes)

    neuron_map = NeuronMap(expert_names, experts_per_block=EXPERTS_PER_BLOCK)

    print("\nAssembling superblocks from checkpoints...")
    block_arrays = assemble_superblocks(
        expert_names=expert_names,
        neuron_map=neuron_map,
        hidden_dim=HIDDEN_DIM,
        context_len=TOTAL_CONTEXT_LEN,
        experts_dir=EXPERTS_DIR,
    )

    print("\nTraining main router...")
    router_W, router_b = train_main_router(
        examples=examples,
        tokenizer=tokenizer,
        theme_blocks=theme_blocks,
    )
    print("\nTraining theme routers...")
    theme_router_arrays = train_theme_routers(
        examples=examples,
        tokenizer=tokenizer,
        theme_blocks=theme_blocks,
        vocab_size=vocab_size,
    )

    dict_map = DictionaryMap(vocab_size=vocab_size)

    print("\nAssembling final moe_model.ruty...")
    _save_final_model(
        expert_names=expert_names,
        neuron_map=neuron_map,
        vocab_size=vocab_size,
        block_arrays=block_arrays,
        dict_map=dict_map,
        router_W=router_W,
        router_b=router_b,
        tokenizer_state=tokenizer.get_state(),
        themes=themes,
        theme_blocks=theme_blocks,
        theme_router_arrays=theme_router_arrays,
    )
