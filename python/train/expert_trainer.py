from __future__ import annotations
import json
import sys
import time
from pathlib import Path
from typing import List
import numpy as np
from python.core.tokenizer import Tokenizer
from python.train.data_loader import _build_pairs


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
    """Обучает одного эксперта с оптимизациями."""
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
    
    # Early Stopping
    best_loss = float('inf')
    patience = 10
    no_improve_count = 0
    best_E = E_loc.copy()
    best_W = W_loc.copy()
    best_b = b_loc.copy()
    best_P = P.copy()
    
    # LR Decay
    decay_start_epoch = max(1, epochs // 2)
    decay_rate = 0.95
    
    for ep in range(1, epochs + 1):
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
            
            np.clip(d_logits, -1.0, 1.0, out=d_logits)
            
            gW = hb.T @ d_logits
            gb = d_logits.sum(axis=0)
            gb[~target_mask] = 0.0
            
            d_h = d_logits @ W_loc.T
            gP = (d_h[:, None, :] * eb).sum(axis=0)
            d_e = d_h[:, None, :] * P[None, :, :]
            
            W_loc -= current_lr * gW
            b_loc -= current_lr * gb
            P -= current_lr * gP
            np.add.at(E_loc, xb, -current_lr * d_e)
        
        last_loss = ep_loss / float(n)
        
        if last_loss < best_loss - 1e-5:
            best_loss = last_loss
            no_improve_count = 0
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
    
    return expert_data
