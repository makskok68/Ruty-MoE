from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

MAX_EXPERTS_PER_THEME_BLOCK = 64
MAX_EXPERTS_PER_ROUTER = 32


@dataclass(frozen=True)
class ThemeBlockSpec:
    name: str
    theme: str
    experts: Tuple[str, ...]
    routers: Tuple[Tuple[str, ...], ...]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "theme": self.theme,
            "experts": list(self.experts),
            "routers": [
                {
                    "experts": list(router),
                    "W": f"theme_router_{self.name}_{router_id}_W",
                    "b": f"theme_router_{self.name}_{router_id}_b",
                }
                for router_id, router in enumerate(self.routers)
            ],
        }


def build_theme_blocks(
    themes: Dict[str, List[str]],
    max_experts_per_block: int = MAX_EXPERTS_PER_THEME_BLOCK,
    max_experts_per_router: int = MAX_EXPERTS_PER_ROUTER,
) -> List[ThemeBlockSpec]:
    """Группирует экспертов темы в логические Theme Blocks."""
    specs: List[ThemeBlockSpec] = []

    for theme, experts in themes.items():
        chunks = [
            experts[i : i + max_experts_per_block]
            for i in range(0, len(experts), max_experts_per_block)
        ]

        for block_id, chunk in enumerate(chunks):
            name = theme if len(chunks) == 1 else f"{theme}__block_{block_id:02d}"
            routers = tuple(
                tuple(chunk[i : i + max_experts_per_router])
                for i in range(0, len(chunk), max_experts_per_router)
            )
            specs.append(
                ThemeBlockSpec(
                    name=name,
                    theme=theme,
                    experts=tuple(chunk),
                    routers=routers,
                )
            )

    return specs


def expert_block_map(specs: List[ThemeBlockSpec]) -> Dict[str, str]:
    return {
        expert: spec.name
        for spec in specs
        for expert in spec.experts
    }


def main_router_examples(examples: List[dict], expert_to_block: Dict[str, str]) -> List[dict]:
    result: List[dict] = []
    for example in examples:
        route = example.get("route") or []
        if not route:
            continue
        block_name = expert_to_block.get(route[0])
        if block_name is None:
            continue
        result.append(
            {
                "prompt": example.get("prompt", ""),
                "text": example.get("text", ""),
                "route": [block_name],
            }
        )
    return result
