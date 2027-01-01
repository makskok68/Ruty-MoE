from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from python.core.schema import NeuronMap
from python.core.tokenizer import Tokenizer
from python.moe.blocks import SuperBlockStore
from python.moe.confidence import CONFIDENCE_SCALE, expert_confidence
from python.moe.router import LinearRouter


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / np.maximum(ex.sum(), 1e-12)


@dataclass
class SelectedExpert:
    expert_id: int
    name: str
    weight: float
    confidence: float
    probs: np.ndarray
    block_name: str


class ThemeRouterEngine:
    """Иерархический роутинг: главный роутер -> Theme Block -> эксперты."""

    def __init__(
        self,
        model_npz,
        meta: dict,
        neuron_map: NeuronMap,
        tokenizer: Tokenizer,
        blocks: SuperBlockStore,
    ) -> None:
        self._npz = model_npz
        self.neuron_map = neuron_map
        self.tokenizer = tokenizer
        self.blocks = blocks

        block_metas = meta["theme_blocks"]
        self.block_metas: Dict[str, dict] = {block["name"]: block for block in block_metas}
        self.main_router = LinearRouter(
            W=model_npz["router_W"],
            b=model_npz["router_b"],
            expert_names=[block["name"] for block in block_metas],
            tokenizer=tokenizer,
        )

        self.theme_routers: Dict[str, List[LinearRouter]] = {}
        for block in block_metas:
            routers: List[LinearRouter] = []
            for router_meta in block["routers"]:
                routers.append(
                    LinearRouter(
                        W=model_npz[router_meta["W"]],
                        b=model_npz[router_meta["b"]],
                        expert_names=list(router_meta["experts"]),
                        tokenizer=tokenizer,
                    )
                )
            self.theme_routers[block["name"]] = routers

        self.expert_to_id = {
            name: idx for idx, name in enumerate(neuron_map.expert_names)
        }

    def select(
        self,
        context_text: str,
        ctx_ids: List[int],
        top_k: int = 2,
        top_k_blocks: int = 1,
        router_temp: float = 1.0,
    ) -> List[SelectedExpert]:
        selected_blocks = self.main_router.select_for_message(
            prompt=context_text,
            top_k=top_k_blocks,
            temperature=router_temp,
        )

        candidates: Dict[int, dict] = {}
        for _block_id, block_name, block_score in selected_blocks:
            if block_name not in self.block_metas:
                continue
            for router in self.theme_routers[block_name]:
                router_selection = router.select_for_message(
                    prompt=context_text,
                    top_k=len(router.expert_names),
                    temperature=router_temp,
                )
                for _expert_id, name, score in router_selection:
                    expert_id = self.expert_to_id.get(name)
                    if expert_id is None:
                        continue
                    prior = float(block_score) * float(score)
                    if expert_id not in candidates or prior > candidates[expert_id]["score"]:
                        candidates[expert_id] = {
                            "name": name,
                            "score": prior,
                            "block_name": block_name,
                        }

        if not candidates:
            return []

        ranked = sorted(candidates.items(), key=lambda item: item[1]["score"], reverse=True)
        pool_size = max(int(top_k) * 2, 4)
        shortlisted = ranked[:pool_size]

        scored: List[dict] = []
        for expert_id, candidate in shortlisted:
            logits, _block_id, _physical_block_name = self.blocks.predict_logits(expert_id, ctx_ids)
            probs = _softmax(logits)
            confidence = expert_confidence(probs)
            combined = candidate["score"] * (confidence / CONFIDENCE_SCALE)
            scored.append(
                {
                    "expert_id": expert_id,
                    "name": candidate["name"],
                    "score": candidate["score"],
                    "combined": combined,
                    "confidence": confidence,
                    "probs": probs,
                    "block_name": candidate["block_name"],
                }
            )

        scored.sort(key=lambda item: item["combined"], reverse=True)
        if not scored:
            return []

        if all(item["combined"] <= 0.0 for item in scored):
            for item in scored:
                item["combined"] = item["score"]

        k = min(max(1, int(top_k)), len(scored))
        selected = scored[:k]
        total = float(sum(item["combined"] for item in selected))
        if total <= 0.0:
            total = float(k)

        result: List[SelectedExpert] = []
        for item in selected:
            weight = item["combined"] / total if total > 0.0 else 1.0 / k
            result.append(
                SelectedExpert(
                    expert_id=item["expert_id"],
                    name=item["name"],
                    weight=weight,
                    confidence=item["confidence"],
                    probs=item["probs"],
                    block_name=item["block_name"],
                )
            )
        return result
