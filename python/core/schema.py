MODEL_NAME = "Ruty T:MoE Nano Experimental:V2"
MODEL_VERSION = 2
MODEL_FORMAT = "ruty-moe-superblock-v2"
BLOCK_FORMAT = "ruty-expert-block-v1"
EXPERTS_PER_BLOCK = 64


def block_name_for(block_id: int) -> str:
    return f"expert_block_{block_id:02d}"


class NeuronMap:
    """Единая карта адресации экспертов внутри суперблоков для упаковщика и роутера."""

    def __init__(self, entries=None, block_size: int = EXPERTS_PER_BLOCK):
        self.block_size = int(block_size)
        self.entries = list(entries) if entries else []
        self._by_id = {}
        self._by_name = {}
        self._rebuild_index()

    def _rebuild_index(self):
        self._by_id.clear()
        self._by_name.clear()
        for entry in self.entries:
            self._by_id[entry["id"]] = entry
            self._by_name[entry["name"]] = entry

    def register(self, expert_id: int, name: str, vocab_size: int, d: int) -> dict:
        expert_id = int(expert_id)
        block_id = expert_id // self.block_size
        slot = expert_id % self.block_size
        entry = {
            "id": expert_id,
            "name": name,
            "block_id": block_id,
            "block_name": block_name_for(block_id),
            "slot": slot,
            "vocab_size": int(vocab_size),
            "d": int(d),
        }
        self.entries.append(entry)
        self._by_id[expert_id] = entry
        self._by_name[name] = entry
        return entry

    def by_id(self, expert_id: int) -> dict | None:
        return self._by_id.get(int(expert_id))

    def by_name(self, name: str) -> dict | None:
        return self._by_name.get(name)

    def groups_by_block(self) -> dict[str, list[dict]]:
        blocks: dict[str, list[dict]] = {}
        for entry in sorted(self.entries, key=lambda e: e["id"]):
            blocks.setdefault(entry["block_name"], []).append(entry)
        return blocks

    def validate(self):
        seen_ids = set()
        seen_names = set()
        seen_slots = set()
        for entry in self.entries:
            eid = entry["id"]
            name = entry["name"]
            slot_key = (entry["block_name"], entry["slot"])
            if eid in seen_ids:
                raise ValueError(f"Duplicate expert id in NeuronMap: {eid}")
            if name in seen_names:
                raise ValueError(f"Duplicate expert name in NeuronMap: {name}")
            if slot_key in seen_slots:
                raise ValueError(f"Slot collision in NeuronMap: {slot_key}")
            seen_ids.add(eid)
            seen_names.add(name)
            seen_slots.add(slot_key)

    def to_dict(self) -> dict:
        self.validate()
        return {
            "block_size": self.block_size,
            "entries": sorted(self.entries, key=lambda e: e["id"]),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "NeuronMap":
        nmap = cls(
            entries=data.get("entries", []),
            block_size=data.get("block_size", EXPERTS_PER_BLOCK),
        )
        nmap.validate()
        return nmap

