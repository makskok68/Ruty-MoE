from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

MODEL_NAME = "Ruty T:MoE Nano Experimental:V2"
MODEL_VERSION = 2
MODEL_FORMAT = "ruty-moe-superblock-v2"
BLOCK_FORMAT = "ruty-expert-block-v1"
EXPERTS_PER_BLOCK = 16

USER_CONTEXT_LEN = 5
RESP_CONTEXT_LEN = 10
TOTAL_CONTEXT_LEN = USER_CONTEXT_LEN + RESP_CONTEXT_LEN


@dataclass(frozen=True)
class ExpertAddress:
    expert_id: int
    name: str
    block_id: int
    slot: int

    @property
    def block_name(self) -> str:
        return f"expert_block_{self.block_id:02d}"


class NeuronMap:
    def __init__(
        self,
        expert_names: List[str],
        experts_per_block: int = EXPERTS_PER_BLOCK,
    ) -> None:
        self.expert_names = list(expert_names)
        self.experts_per_block = int(experts_per_block)
        self._by_name: Dict[str, int] = {
            name: idx for idx, name in enumerate(self.expert_names)
        }

    def __len__(self) -> int:
        return len(self.expert_names)

    def address(self, expert_id: int) -> ExpertAddress:
        if expert_id < 0 or expert_id >= len(self.expert_names):
            raise IndexError(f"expert_id out of range: {expert_id}")
        block_id = expert_id // self.experts_per_block
        slot = expert_id % self.experts_per_block
        return ExpertAddress(
            expert_id=expert_id,
            name=self.expert_names[expert_id],
            block_id=block_id,
            slot=slot,
        )

    def address_by_name(self, name: str) -> ExpertAddress:
        return self.address(self._by_name[name])

    def num_blocks(self) -> int:
        if not self.expert_names:
            return 0
        return (len(self.expert_names) + self.experts_per_block - 1) // self.experts_per_block

    def to_dict(self) -> dict:
        return {
            "experts_per_block": self.experts_per_block,
            "experts": [
                {
                    "id": i,
                    "name": addr.name,
                    "block_id": addr.block_id,
                    "block_name": addr.block_name,
                    "slot": addr.slot,
                }
                for i in range(len(self.expert_names))
                for addr in (self.address(i),)
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "NeuronMap":
        entries = sorted(data["experts"], key=lambda e: int(e["id"]))
        names = [str(e["name"]) for e in entries]
        epb = int(data.get("experts_per_block", EXPERTS_PER_BLOCK))
        return cls(expert_names=names, experts_per_block=epb)

