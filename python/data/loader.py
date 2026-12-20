from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple


def _extract_pair(rec: dict) -> Tuple[str, str]:
    prompt = ""
    response = ""

    msgs = rec.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "").strip().lower()
            content = str(m.get("content") or "").strip()
            if role == "user" and not prompt:
                prompt = content
            elif role == "assistant" and not response:
                response = content

    if not prompt:
        prompt = str(rec.get("prompt") or "").strip()
    if not response:
        response = str(rec.get("response") or rec.get("text") or "").strip()

    return prompt, response


def _load_registry_entries(dataset_dir: Path) -> List[Tuple[str, str]]:
    reg_path = dataset_dir / "registry.json"
    if not reg_path.exists():
        return [(p.name, p.stem) for p in sorted(dataset_dir.glob("*.jsonl"))]

    raw = json.loads(reg_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        items = raw.get("datasets") or raw.get("entries") or raw.get("files") or []
    else:
        items = []

    result: List[Tuple[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        fname = item.get("file") or item.get("filename") or item.get("path")
        expert = item.get("expert") or item.get("domain") or item.get("name")
        if fname and expert:
            result.append((Path(str(fname)).name, str(expert)))

    if not result:
        return [(p.name, p.stem) for p in sorted(dataset_dir.glob("*.jsonl"))]
    return result


def load_dataset(dataset_dir: Path) -> Tuple[List[dict], List[str]]:
    dataset_dir = Path(dataset_dir)
    entries = _load_registry_entries(dataset_dir)

    examples: List[dict] = []
    expert_names: List[str] = []
    counts: Dict[str, int] = {}
    skipped_no_text = 0
    skipped_no_route = 0

    for fname, expert in entries:
        if expert not in expert_names:
            expert_names.append(expert)
            counts[expert] = 0

        path = dataset_dir / fname
        if not path.exists():
            print(f"  [WARN] Missing file: {fname}")
            continue

        file_count = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue

                prompt, response = _extract_pair(rec)
                if not response:
                    skipped_no_text += 1
                    continue

                route = [expert] if expert else []
                if not route:
                    skipped_no_route += 1
                    continue

                examples.append(
                    {
                        "prompt": prompt,
                        "text": response,
                        "route": route,
                    }
                )
                file_count += 1

        counts[expert] = counts.get(expert, 0) + file_count
        print(f"  {fname:<24} -> {file_count:4d} examples")

    print(
        f"Total loaded: {len(examples)} "
        f"(skipped no_text={skipped_no_text}, no_route={skipped_no_route})"
    )
    empty = [name for name in expert_names if counts.get(name, 0) == 0]
    if empty:
        print(f"[WARN] Domains with 0 examples: {empty}")

    return examples, expert_names

