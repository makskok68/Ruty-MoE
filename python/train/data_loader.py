from __future__ import annotations
from typing import List, Tuple
import numpy as np
from python.core.tokenizer import BOS_ID, EOS_ID, UNK_ID, Tokenizer


def _extract_prompt_response(ex: dict) -> Tuple[str, str]:
    """Извлекает prompt и response из примера."""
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
    """Создаёт user context фиксированной длины."""
    if len(prompt_ids) >= user_ctx_len:
        return list(prompt_ids[-user_ctx_len:])
    return [bos_id] * (user_ctx_len - len(prompt_ids)) + list(prompt_ids)


def _build_pairs(
    examples: List[dict],
    tokenizer: Tokenizer,
    user_ctx_len: int,
    resp_ctx_len: int,
) -> Tuple[np.ndarray, np.ndarray, List[int], List[int]]:
    """Строит пары (context, target) для обучения."""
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
