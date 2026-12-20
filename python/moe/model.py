import json
import random
from pathlib import Path

import numpy as np

from python.core.schema import NeuronMap
from python.core.tokenizer import BOS_ID, EOS_ID, SPECIAL_TOKENS, Tokenizer
from python.moe.blocks import SuperBlockStore
from python.moe.router import LinearRouter


SPECIAL_COUNT = len(SPECIAL_TOKENS)


class MoEModel:
    def __init__(self, model_path: str | Path, blocks_dir: str | Path | None = None):
        model_path = Path(model_path)
        with np.load(model_path, allow_pickle=False) as archive:
            if "metadata_json" not in archive:
                raise ValueError("NPZ archive has no metadata_json")
            meta = json.loads(str(archive["metadata_json"].item()))

            self.format = meta["format"]
            self.name = meta.get("name", "Unknown")
            self.version = meta.get("version", 0)
            self.context_len = int(meta.get("context_len", 1))

            self.tokenizer = Tokenizer.from_dict(meta["tokenizer"])
            self.neuron_map = NeuronMap.from_dict(meta["neuron_map"])

            router_W = np.array(archive["router_W"], dtype=np.float32)
            router_b = np.array(archive["router_b"], dtype=np.float32)

        self.router = LinearRouter(router_W, router_b, self.tokenizer, self.neuron_map)
        target_blocks_dir = Path(blocks_dir) if blocks_dir else model_path.parent / "blocks"
        self.blocks = SuperBlockStore(target_blocks_dir, self.neuron_map)

    def _initial_known_ids(self, prompt: str) -> list[int]:
        return [i for i in self.tokenizer.encode(prompt) if i >= SPECIAL_COUNT]

    def route(self, prompt: str, top_k: int = 2, temperature: float = 1.0) -> list[tuple[str, float]]:
        ids, weights = self.router.select_for_message(
            prompt, top_k=top_k, temperature=temperature
        )
        result = []
        for eid, w in zip(ids, weights):
            entry = self.neuron_map.by_id(int(eid))
            if entry is not None:
                result.append((entry["name"], float(w)))
        return result

    def generate(
        self,
        prompt: str,
        steps: int = 12,
        sample: bool = False,
        temperature: float = 1.0,
        router_temperature: float = 1.0,
        top_k: int = 2,
        rng: random.Random | None = None,
        debug: bool = False,
    ) -> str:
        rng = rng or random.Random()
        prompt_tokens = self.tokenizer.tokenize(prompt)
        known_ids = self._initial_known_ids(prompt)
        if not known_ids:
            if debug:
                print(f"[debug] tokens={prompt_tokens} -> no known tokens")
            return "Не нашёл знакомых слов в запросе."

        # Роутинг один раз на всё сообщение:
        active_ids, active_weights = self.router.select_for_message(
            prompt, top_k=top_k, temperature=router_temperature
        )

        # Берём последние context_len токенов и дополняем слева <bos>.
        tail = known_ids[-self.context_len:]
        context = [BOS_ID] * max(0, self.context_len - len(tail)) + tail
        out_ids = list(tail)

        if debug:
            ctx_words = [self.tokenizer.vocab[i] for i in context]
            print(f"[debug] prompt_tokens={prompt_tokens}")
            print(f"[debug] context_len={self.context_len} | init_context={ctx_words}")
            print(
                f"[debug] mode={'sample' if sample else 'greedy'} "
                f"temp={temperature} router_temp={router_temperature} top_k={top_k}"
            )
            for eid, w in zip(active_ids, active_weights):
                entry = self.neuron_map.by_id(int(eid))
                if entry is not None:
                    print(
                        f"[debug] active expert id={entry['id']:02d} ({entry['name']}) "
                        f"weight={w:.4f} -> {entry['block_name']}[slot={entry['slot']}]"
                    )

        for step in range(1, steps + 1):
            probs = self.blocks.next_token_probs(active_ids, active_weights, context)

            if sample:
                temp = max(float(temperature), 1e-4)
                valid = probs > 1e-12
                if not np.any(valid):
                    if debug:
                        print(f"[debug] step {step:02d}: no valid candidates, stopping")
                    break
                scaled = np.full_like(probs, -np.inf, dtype=np.float64)
                scaled[valid] = np.log(probs[valid]) / temp
                scaled[valid] -= np.max(scaled[valid])
                exps = np.zeros_like(probs, dtype=np.float64)
                exps[valid] = np.exp(scaled[valid])
                probs = exps / exps.sum()

                r = rng.random()
                acc = 0.0
                next_id = int(np.where(valid)[0][-1])
                for idx, p in enumerate(probs):
                    if p <= 0.0:
                        continue
                    acc += p
                    if r <= acc:
                        next_id = idx
                        break
            else:
                next_id = int(np.argmax(probs))

            if debug:
                nonzero = int(np.sum(probs > 1e-9))
                top_idx = np.argsort(probs)[::-1][:3]
                top_str = ", ".join(
                    f"'{self.tokenizer.vocab[int(i)]}':{probs[int(i)]:.3f}"
                    for i in top_idx if probs[int(i)] > 1e-9
                )
                ctx_str = " ".join(self.tokenizer.vocab[i] for i in context)
                print(
                    f"[debug] step {step:02d}: [{ctx_str}] "
                    f"-> '{self.tokenizer.vocab[next_id]}' (p={probs[next_id]:.3f}) "
                    f"| candidates={nonzero} | top3=[{top_str}]"
                )

            if next_id == EOS_ID:
                if debug:
                    print(f"[debug] step {step:02d}: hit <eos>, stopping")
                break

            out_ids.append(next_id)
            context = context[1:] + [next_id]

        return self.tokenizer.decode(out_ids)

