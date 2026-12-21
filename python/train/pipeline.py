from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from python.core.dictionary import WORDS_PER_DICT_BLOCK, DictionaryMap, pack_dictionary_blocks
from python.core.schema import (
    BLOCK_FORMAT,
    EXPERTS_PER_BLOCK,
    MODEL_FORMAT,
    MODEL_NAME,
    MODEL_VERSION,
    RESP_CONTEXT_LEN,
    TOTAL_CONTEXT_LEN,
    USER_CONTEXT_LEN,
    NeuronMap,
)
from python.core.tokenizer import BOS_ID, EOS_ID, UNK_ID, Tokenizer
from python.data.loader import load_dataset
from python.moe.blocks import pack_superblocks_arrays
from python.moe.router import train_router

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "dataset"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "moe_model.npz"

# Новые пути для инкрементального сохранения
EXPERTS_DIR = ARTIFACTS_DIR / "experts"
BLOCKS_DIR = ARTIFACTS_DIR / "blocks"
BLOCKS_EXPERTS_DIR = BLOCKS_DIR / "experts"
BLOCKS_DICT_DIR = BLOCKS_DIR / "dictionary"

MAX_VOCAB = 25600
MIN_FREQ = 1
HIDDEN_DIM = 128
BATCH_SIZE = 64
LR = 0.5


def _extract_prompt_response(ex: dict) -> Tuple[str, str]:
    prompt = ex.get("prompt") or ""
    response = ex.get("text") or ex.get("response") or ""
    if (not prompt or not response) and isinstance(ex.get("messages"), list):
        for m in ex["messages"]:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            content = str(m.get("content") or "").strip()
            if role == "user" and not prompt:
                prompt = content
            elif role == "assistant" and not response:
                response = content
    return str(prompt).strip(), str(response).strip()


def make_user_context(prompt_ids: List[int], user_ctx_len: int, bos_id: int = BOS_ID) -> List[int]:
    if len(prompt_ids) >= user_ctx_len:
        return list(prompt_ids[-user_ctx_len:])
    return [bos_id] * (user_ctx_len - len(prompt_ids)) + list(prompt_ids)


def _build_pairs(
    examples: List[dict],
    tokenizer: Tokenizer,
    user_ctx_len: int,
    resp_ctx_len: int,
) -> Tuple[np.ndarray, np.ndarray, List[int], List[int]]:
    ctx_rows: List[List[int]] = []
    targets: List[int] = []
    seen_all = set([UNK_ID, BOS_ID, EOS_ID])
    seen_targets = set()

    for ex in examples:
        prompt, response = _extract_prompt_response(ex)
        if not response:
            continue
        user_ids = tokenizer.encode(prompt) if prompt else []
        resp_ids = tokenizer.encode(response) + [EOS_ID]

        user_ctx = make_user_context(user_ids, user_ctx_len, BOS_ID)
        resp_ctx = [BOS_ID] * resp_ctx_len

        seen_all.update(user_ctx)
        seen_all.update(resp_ids)
        seen_targets.update(resp_ids)

        for target_id in resp_ids:
            ctx_rows.append(user_ctx + resp_ctx)
            targets.append(target_id)
            if resp_ctx_len > 0:
                resp_ctx = resp_ctx[1:] + [target_id]

    if not ctx_rows:
        return (
            np.zeros((0, user_ctx_len + resp_ctx_len), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            sorted(seen_all),
            sorted(seen_targets),
        )

    return (
        np.asarray(ctx_rows, dtype=np.int64),
        np.asarray(targets, dtype=np.int64),
        sorted(seen_all),
        sorted(seen_targets),
    )


def save_expert_checkpoint(expert_id: int, name: str, expert_data: dict, path: Path) -> None:
    """Сохраняет обученного эксперта в отдельный чекпоинт."""
    archive = {
        "E": expert_data["E"],
        "W": expert_data["W"],
        "b": expert_data["b"],
        "P": expert_data["P"],
        "meta": np.array(json.dumps({
            "expert_id": expert_id,
            "name": name,
        }, ensure_ascii=False)),
    }
    np.savez_compressed(path, **archive)


def load_expert_checkpoint(path: Path) -> dict:
    """Лениво загружает эксперта из чекпоинта."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"].item()))
        return {
            "name": meta["name"],
            "expert_id": meta["expert_id"],
            "E": data["E"],
            "W": data["W"],
            "b": data["b"],
            "P": data["P"],
        }

def _train_single_expert(
    expert_id: int,
    name: str,
    examples: List[dict],
    tokenizer: Tokenizer,
    vocab_size: int,
    hidden_dim: int,
    user_ctx_len: int,
    resp_ctx_len: int,
    epochs: int,
    repeats: int,
    lr: float,
    batch_size: int,
    seed: int = 42,
) -> dict:
    t0 = time.perf_counter()
    ctx_len = user_ctx_len + resp_ctx_len
    X_full, y_full, local_ids, target_global_ids = _build_pairs(
        examples, tokenizer, user_ctx_len, resp_ctx_len
    )

    E_full = np.zeros((vocab_size, hidden_dim), dtype=np.float32)
    W_full = np.zeros((hidden_dim, vocab_size), dtype=np.float32)
    b_full = np.full((vocab_size,), -1e4, dtype=np.float32)
    P = np.ones((ctx_len, hidden_dim), dtype=np.float32) / float(max(ctx_len, 1))

    if len(y_full) == 0:
        print(f"Expert {expert_id:02d} ({name}): skipped (0 pairs)")
        return {"name": name, "E": E_full, "W": W_full, "b": b_full, "P": P}

    id_to_local = {gid: lid for lid, gid in enumerate(local_ids)}
    v_local = len(local_ids)

    X_loc = np.vectorize(id_to_local.__getitem__)(X_full).astype(np.int64)
    y_loc = np.asarray([id_to_local[int(g)] for g in y_full], dtype=np.int64)

    if repeats > 1:
        X_loc = np.tile(X_loc, (repeats, 1))
        y_loc = np.tile(y_loc, repeats)

    rng = np.random.default_rng(seed + expert_id)
    E_loc = rng.normal(0.0, 0.1, size=(v_local, hidden_dim)).astype(np.float32)
    W_loc = rng.normal(0.0, 0.1, size=(hidden_dim, v_local)).astype(np.float32)
    b_loc = np.zeros((v_local,), dtype=np.float32)

    target_mask = np.zeros((v_local,), dtype=bool)
    for gid in target_global_ids:
        target_mask[id_to_local[gid]] = True
    b_loc[~target_mask] = -1e4

    n = len(y_loc)
    last_loss = 0.0
    
    # === ОПТИМИЗАЦИЯ 1: Early Stopping ===
    best_loss = float('inf')
    patience = 10  # Стоп, если loss не улучшается 10 эпох подряд
    no_improve_count = 0
    best_E = E_loc.copy()
    best_W = W_loc.copy()
    best_b = b_loc.copy()
    best_P = P.copy()
    
    # === ОПТИМИЗАЦИЯ 2: LR Decay ===
    decay_start_epoch = max(1, epochs // 2)  # Начинаем уменьшать LR с середины обучения
    decay_rate = 0.95  # Уменьшаем LR на 5% каждую эпоху после decay_start_epoch

    for ep in range(1, epochs + 1):
        # === LR Decay: уменьшаем learning rate после определённой эпохи ===
        if ep > decay_start_epoch:
            current_lr = lr * (decay_rate ** (ep - decay_start_epoch))
        else:
            current_lr = lr
        
        perm = rng.permutation(n)
        ep_loss = 0.0
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            xb = X_loc[idx]
            yb = y_loc[idx]
            bs = len(yb)

            eb = E_loc[xb]
            hb = (eb * P[None, :, :]).sum(axis=1)
            logits = hb @ W_loc + b_loc
            logits[:, ~target_mask] = -0.5
            logits -= logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits)
            exp_l[:, ~target_mask] = 0.0
            probs = exp_l / np.maximum(exp_l.sum(axis=1, keepdims=True), 1e-12)

            p_true = np.maximum(probs[np.arange(bs), yb], 1e-12)
            ep_loss += float(-np.log(p_true).sum())

            d_logits = probs
            d_logits[np.arange(bs), yb] -= 1.0
            d_logits /= float(bs)
            
            # === ОПТИМИЗАЦИЯ 3: Gradient Clipping ===
            np.clip(d_logits, -1.0, 1.0, out=d_logits)

            gW = hb.T @ d_logits
            gb = d_logits.sum(axis=0)
            gb[~target_mask] = 0.0

            d_h = d_logits @ W_loc.T
            gP = (d_h[:, None, :] * eb).sum(axis=0)
            d_e = d_h[:, None, :] * P[None, :, :]

            # Используем current_lr вместо фиксированного lr
            W_loc -= current_lr * gW
            b_loc -= current_lr * gb
            P -= current_lr * gP
            np.add.at(E_loc, xb, -current_lr * d_e)

        last_loss = ep_loss / float(n)
        
        # === Early Stopping Logic ===
        if last_loss < best_loss - 1e-5:  # Значительное улучшение
            best_loss = last_loss
            no_improve_count = 0
            # Сохраняем лучшие веса
            best_E = E_loc.copy()
            best_W = W_loc.copy()
            best_b = b_loc.copy()
            best_P = P.copy()
        else:
            no_improve_count += 1
        
        if ep == 1 or ep % 5 == 0 or ep == epochs or no_improve_count >= patience:
            sys.stdout.write(
                f"\rExpert {expert_id:02d} ({name}): loss {last_loss:.4f} (best={best_loss:.4f}) | "
                f"epoch {ep:3d} | lr={current_lr:.4f}"
            )
            sys.stdout.flush()
        
        if no_improve_count >= patience:
            print(f"\n  [early_stop] Stopped at epoch {ep} (no improvement for {patience} epochs)")
            # Восстанавливаем лучшие веса
            E_loc = best_E
            W_loc = best_W
            b_loc = best_b
            P = best_P
            break

    dt = time.perf_counter() - t0
    sys.stdout.write("\n")
    print(
        f"Ending... seen={v_local}/{vocab_size} | "
        f"ctx={user_ctx_len}+{resp_ctx_len} | pairs={len(y_full)} | time={dt:.2f}s | "
        f"best_loss={best_loss:.4f}"
    )

    local_idx = np.asarray(local_ids, dtype=np.int64)
    E_full[local_idx] = E_loc
    W_full[:, local_idx] = W_loc
    b_full[local_idx] = b_loc
    b_full[~np.isin(np.arange(vocab_size), target_global_ids)] = -1e4

    expert_data = {"name": name, "E": E_full, "W": W_full, "b": b_full, "P": P}

    checkpoint_path = EXPERTS_DIR / f"expert_checkpoint_{expert_id:02d}.npz"
    save_expert_checkpoint(expert_id, name, expert_data, checkpoint_path)
    print(f"  [checkpoint] Saved to {checkpoint_path}")

    return {"name": name, "expert_id": expert_id}

def assemble_superblocks(
    expert_names: List[str],
    neuron_map: NeuronMap,
    vocab_size: int,
    hidden_dim: int,
    context_len: int,
) -> Dict[str, np.ndarray]:
    """Лениво собирает суперблоки из индивидуальных чекпоинтов."""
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
            checkpoint_path = EXPERTS_DIR / f"expert_checkpoint_{expert_id:02d}.npz"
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

        # Сохраняем суперблок в отдельный файл
        block_path = BLOCKS_EXPERTS_DIR / f"{block_name}.npz"
        np.savez_compressed(block_path, **{k: v for k, v in packed.items() if k.startswith(block_name)})
        print(f"  [assemble] Saved superblock to {block_path}")

    return packed


def run_training() -> None:
    t_total = time.perf_counter()

    # Создаём все необходимые директории
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    EXPERTS_DIR.mkdir(parents=True, exist_ok=True)
    BLOCKS_EXPERTS_DIR.mkdir(parents=True, exist_ok=True)
    BLOCKS_DICT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading examples...")
    examples, expert_names = load_dataset(DATASET_DIR)

    all_texts: List[str] = []
    by_expert: Dict[str, List[dict]] = {name: [] for name in expert_names}
    for ex in examples:
        prompt, response = _extract_prompt_response(ex)
        if prompt:
            all_texts.append(prompt)
        if response:
            all_texts.append(response)
        route = ex.get("route") or []
        if isinstance(route, str):
            route = [route]
        for r in route:
            if r in by_expert:
                by_expert[r].append(ex)

    tokenizer = Tokenizer()
    tokenizer.fit(all_texts, max_vocab=MAX_VOCAB, min_freq=MIN_FREQ)
    vocab_size = len(tokenizer.vocab)
    print(f"\nShared tokenizer vocab: {vocab_size} (cap={MAX_VOCAB}, min_freq={MIN_FREQ})")

    if len(examples) > 2000:
        epochs = 40
        repeats = 1
    else:
        epochs = 230
        repeats = 2

    print(
        f"Hyperparams: D={HIDDEN_DIM}, USER_CTX={USER_CONTEXT_LEN}, "
        f"RESP_CTX={RESP_CONTEXT_LEN}, EPOCHS={epochs}, REPEATS={repeats}, "
        f"LR={LR}, BATCH_SIZE={BATCH_SIZE}, EXPERTS_PER_BLOCK={EXPERTS_PER_BLOCK}"
    )

    neuron_map = NeuronMap(expert_names, experts_per_block=EXPERTS_PER_BLOCK)

    print("\nTraining experts...")
    expert_metadata: List[dict] = []

    for expert_id, name in enumerate(expert_names):
        exp_meta = _train_single_expert(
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
        )
        addr = neuron_map.address(expert_id)
        print(f"  -> mapped to {addr.block_name}[slot={addr.slot}]")
        expert_metadata.append(exp_meta)

    print("\nAssembling superblocks from checkpoints...")
    block_arrays = assemble_superblocks(
        expert_names=expert_names,
        neuron_map=neuron_map,
        vocab_size=vocab_size,
        hidden_dim=HIDDEN_DIM,
        context_len=TOTAL_CONTEXT_LEN,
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

    # Сохраняем словари в отдельные файлы
    for block_id in range(dict_map.num_blocks()):
        block_name = dict_map.block_name(block_id)
        block_path = BLOCKS_DICT_DIR / f"{block_name}.npz"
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
        "hidden_dim": HIDDEN_DIM,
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

    np.savez_compressed(MODEL_PATH, **archive)
    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(
        f"Saved {MODEL_PATH} ({size_mb:.2f} MB) | "
        f"blocks={neuron_map.num_blocks()} (cap={EXPERTS_PER_BLOCK}/block) | "
        f"dict_blocks={dict_map.num_blocks()} | "
        f"total_time={time.perf_counter() - t_total:.2f}s"
    )
