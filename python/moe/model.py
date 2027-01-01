from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from python.core.binary import BinaryModelReader, is_binary_file
from python.core.dictionary import DictionaryBlockStore, DictionaryMap
from python.core.schema import NeuronMap
from python.core.tokenizer import BOS_ID, EOS_ID, UNK_ID, Tokenizer
from python.moe.blocks import SuperBlockStore
from python.moe.router import LinearRouter
from python.moe.theme import ThemeRouterEngine

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "moe_model.ruty"


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / np.maximum(ex.sum(), 1e-12)


def _sample_from_probs(
    probs: np.ndarray,
    temperature: float,
    top_tokens: int,
    rng: np.random.Generator,
) -> Tuple[int, float, List[Tuple[int, float]]]:
    v = probs.shape[0]
    k = max(1, min(int(top_tokens), v))
    if k < v:
        cand_idx = np.argpartition(probs, -k)[-k:]
    else:
        cand_idx = np.arange(v)

    cand_probs = probs[cand_idx]
    order = np.argsort(cand_probs)[::-1]
    cand_idx = cand_idx[order]
    cand_probs = cand_probs[order]

    valid = cand_probs > 1e-12
    if not np.any(valid):
        return int(cand_idx[0]), float(cand_probs[0]), [(int(cand_idx[0]), float(cand_probs[0]))]

    v_idx = cand_idx[valid]
    v_probs = cand_probs[valid]

    temp = max(float(temperature), 1e-6)
    scaled_logits = np.log(v_probs) / temp
    scaled_probs = _softmax(scaled_logits)

    top_preview = [(int(v_idx[i]), float(scaled_probs[i])) for i in range(min(5, len(v_idx)))]
    choice = int(rng.choice(len(v_idx), p=scaled_probs))
    return int(v_idx[choice]), float(scaled_probs[choice]), top_preview


class RutyMoEModel:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists() and self.model_path.suffix == ".ruty":
            legacy_path = self.model_path.with_suffix(".npz")
            if legacy_path.exists():
                self.model_path = legacy_path

        if is_binary_file(self.model_path):
            self._npz = BinaryModelReader(self.model_path)
            self.meta: dict = self._npz.metadata
        else:
            self._npz = np.load(self.model_path, allow_pickle=False)
            self.meta = json.loads(str(self._npz["metadata_json"].item()))

        self.vocab_size = int(self.meta["vocab_size"])
        self.context_len = int(self.meta.get("context_len", 3))
        self.user_context_len = int(self.meta.get("user_context_len", 0))
        self.resp_context_len = int(self.meta.get("resp_context_len", self.context_len))

        self.neuron_map = NeuronMap.from_dict(self.meta["neuron_map"])
        self.blocks = SuperBlockStore(
            self._npz,
            self.neuron_map,
            blocks_dir=self.model_path.parent / "blocks",
            vocab_size=self.vocab_size,
        )

        dict_map = DictionaryMap.from_dict(self.meta["dictionary_map"])
        self.dict_store = DictionaryBlockStore(
            self._npz,
            dict_map,
            dict_dir=self.model_path.parent / "dictionary",
        )
        tok_state = self.meta.get("tokenizer")
        if tok_state:
            self.tokenizer = Tokenizer.from_state(tok_state)
            self.vocab: List[str] = list(self.tokenizer.vocab)
        else:
            self.vocab = self.dict_store.load_all_words()
            self.tokenizer = Tokenizer()
            self.tokenizer.set_vocab(self.vocab)

        if self.meta.get("theme_blocks"):
            self.theme_engine = ThemeRouterEngine(
                self._npz,
                self.meta,
                self.neuron_map,
                self.tokenizer,
                self.blocks,
            )
            self.router = None
        else:
            self.theme_engine = None
            self.router = LinearRouter(
                W=self._npz["router_W"],
                b=self._npz["router_b"],
                expert_names=self.neuron_map.expert_names,
                tokenizer=self.tokenizer,
            )

    def _init_context(self, prompt_ids: List[int]) -> Tuple[List[int], List[int]]:
        # ЖЕСТКОЕ ограничение: длина контекста ДОЛЖНА совпадать с размером матрицы P в весах.
        # Ошибка (4,20) vs (15,20) говорит о том, что модель обучалась с context_len=4.
        target_len = self.context_len
        
        if len(prompt_ids) >= target_len:
            # Если промпт длинный, берем только последние target_len токенов (скользящее окно)
            ctx = list(prompt_ids[-target_len:])
        else:
            # Если короткий, дополняем <bos> слева до нужной длины
            pad_len = target_len - len(prompt_ids)
            ctx = [BOS_ID] * pad_len + list(prompt_ids)
            
        # Возвращаем пустой user_ctx, а весь рабочий контекст кладем в resp_ctx.
        # В цикле generate() будет делаться ctx = user_ctx + resp_ctx, 
        # а затем resp_ctx = resp_ctx[1:] + [next_id], что идеально сохранит длину target_len.
        return [], ctx

    def generate(
        self,
        prompt: str,
        steps: int = 32,
        top_k: int = 2,
        top_tokens: int = 10,
        temperature: float = 1.0,
        router_temp: float = 1.0,
        sample: bool = False,
        show_route: bool = False,
        debug: bool = False,
        seed: Optional[int] = None,
        top_k_blocks: int = 1,
    ) -> str:
        rng = np.random.default_rng(seed)
        prompt_ids = self.tokenizer.encode(prompt)
        user_ctx, resp_ctx = self._init_context(prompt_ids)

        if self.theme_engine is None:
            selected = self.router.select_for_message(
                prompt=prompt,
                top_k=top_k,
                temperature=router_temp,
            )
        else:
            selected = None

        if debug:
            p_toks = [self.vocab[i] if i < len(self.vocab) else "<unk>" for i in prompt_ids]
            print(f"[debug] prompt_tokens={p_toks}")
            if self.user_context_len > 0:
                u_toks = [self.vocab[i] for i in user_ctx]
                print(
                    f"[debug] user_ctx({self.user_context_len})={u_toks} | "
                    f"resp_ctx_len={self.resp_context_len}"
                )
            else:
                c_toks = [self.vocab[i] for i in resp_ctx]
                print(f"[debug] context_len={self.context_len} | init_context={c_toks}")
            print(
                f"[debug] dict_blocks={self.dict_store.dict_map.num_blocks()} "
                f"(total={len(self.vocab)})"
            )
            print(
                f"[debug] mode={'sample' if sample else 'greedy'} temp={temperature} "
                f"router_temp={router_temp} top_k={top_k} top_tokens={top_tokens}"
            )

        if (show_route or debug) and selected is not None:
            prefix = "[debug]" if debug else "[route]"
            for eid, name, weight in selected:
                addr = self.neuron_map.address(eid)
                print(
                    f"{prefix} active expert id={eid:02d} ({name}) "
                    f"weight={weight:.4f} -> {addr.block_name}[slot={addr.slot}]"
                )

        generated: List[int] = []
        for step in range(1, steps + 1):
            ctx = user_ctx + resp_ctx
            mix_probs = np.zeros((self.vocab_size,), dtype=np.float32)

            if self.theme_engine is not None:
                context_text = self.tokenizer.decode(ctx)
                theme_selected = self.theme_engine.select(
                    context_text=context_text,
                    ctx_ids=ctx,
                    top_k=top_k,
                    top_k_blocks=top_k_blocks,
                    router_temp=router_temp,
                )
                for item in theme_selected:
                    mix_probs += float(item.weight) * item.probs
                if show_route or debug:
                    prefix = "[debug]" if debug else "[route]"
                    for item in theme_selected:
                        print(
                            f"{prefix} step {step:02d}: {item.name} "
                            f"confidence={item.confidence:.2f} weight={item.weight:.4f} "
                            f"block={item.block_name}"
                        )
            else:
                for eid, _name, weight in selected:
                    logits, _bid, _bname = self.blocks.predict_logits(eid, ctx)
                    e_probs = _softmax(logits)
                    mix_probs += float(weight) * e_probs

            if sample:
                next_id, picked_p, top_preview = _sample_from_probs(
                    mix_probs, temperature, top_tokens, rng
                )
            else:
                k = max(1, min(int(top_tokens), self.vocab_size))
                cand_idx = (
                    np.argpartition(mix_probs, -k)[-k:]
                    if k < self.vocab_size
                    else np.arange(self.vocab_size)
                )
                order = np.argsort(mix_probs[cand_idx])[::-1]
                cand_idx = cand_idx[order]
                valid = mix_probs[cand_idx] > 1e-12
                if np.any(valid):
                    v_idx = cand_idx[valid]
                    v_probs = _softmax(np.log(mix_probs[v_idx]) / max(temperature, 1e-6))
                    next_id = int(v_idx[0])
                    picked_p = float(v_probs[0])
                    top_preview = [
                        (int(v_idx[i]), float(v_probs[i])) for i in range(min(5, len(v_idx)))
                    ]
                else:
                    next_id = EOS_ID
                    picked_p = 1.0
                    top_preview = [(EOS_ID, 1.0)]

            if debug:
                shown_ctx = " ".join(self.vocab[i] for i in ctx[-5:])
                top_str = ", ".join(
                    f"'{self.vocab[i]}':{p:.3f}" for i, p in top_preview
                )
                print(
                    f"[debug] step {step:02d}: [... {shown_ctx}] -> "
                    f"'{self.vocab[next_id]}' (p={picked_p:.3f}) | "
                    f"pool={top_tokens} | top=[{top_str}]"
                )

            if next_id == EOS_ID:
                break
            generated.append(next_id)
            if self.resp_context_len > 0:
                resp_ctx = resp_ctx[1:] + [next_id]

        return self.tokenizer.decode(prompt_ids + generated)

    def close(self) -> None:
        self._npz.close()

