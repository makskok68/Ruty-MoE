from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class ThemeSpec:
    theme: str
    selectors: Tuple[str, ...]


def _selectors(value) -> Tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list):
        return tuple(str(item) for item in value)
    return ()


def _from_mapping(mapping: dict) -> List[ThemeSpec]:
    specs: List[ThemeSpec] = []
    for theme, value in mapping.items():
        selectors = _selectors(value)
        if selectors:
            specs.append(ThemeSpec(str(theme), selectors))
    return specs


def parse_registry(path: Path) -> Optional[List[ThemeSpec]]:
    """Возвращает None, если registry нет, пуст или имеет неизвестный формат."""
    path = Path(path)
    if not path.exists():
        return None

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"  [WARN] Cannot read registry {path}: {exc}")
        return None

    if not raw:
        return None

    if isinstance(raw, dict) and isinstance(raw.get("datasets"), list):
        specs: List[ThemeSpec] = []
        for item in raw["datasets"]:
            if not isinstance(item, dict):
                continue
            fname = item.get("file") or item.get("filename") or item.get("path")
            expert = item.get("expert") or item.get("domain") or item.get("name")
            if fname and expert:
                specs.append(ThemeSpec(str(expert), (str(fname),)))
        return specs or None

    if isinstance(raw, dict) and isinstance(raw.get("themes"), dict):
        return _from_mapping(raw["themes"]) or None

    if isinstance(raw, dict):
        mapping = {
            key: value
            for key, value in raw.items()
            if key not in {"version", "text_key"}
        }
        if mapping and all(isinstance(value, (str, list)) for value in mapping.values()):
            return _from_mapping(mapping) or None

    return None
