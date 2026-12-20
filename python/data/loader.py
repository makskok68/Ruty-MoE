import json
from collections import Counter
from pathlib import Path


ROUTE_ALIASES = {
    "math": "mathematics",
    "code": "python_code",
    "safety": "other",
}


def map_route(name: str, expert_names: set[str]) -> str | None:
    mapped = ROUTE_ALIASES.get(name, name)
    return mapped if mapped in expert_names else None


def extract_prompt(record: dict) -> str:
    messages = record.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user":
                return str(msg.get("content") or "")
    return str(record.get("prompt") or "")


def extract_response(record: dict, text_key: str = "text") -> str:
    messages = record.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                return str(msg.get("content") or "")
    return str(record.get("response") or record.get(text_key) or "")


def load_examples(dataset_dir: str | Path, domain_names: list[str], verbose: bool = True) -> list[dict]:
    dataset_dir = Path(dataset_dir)
    registry_path = dataset_dir / "registry.json"

    if not registry_path.exists():
        raise FileNotFoundError(f"Dataset registry not found: {registry_path}")

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    text_key = registry.get("text_key", "text")

    name_to_id = {name: i for i, name in enumerate(domain_names)}
    expert_names = set(name_to_id)

    examples = []
    loaded_by_domain = Counter()
    skipped_no_text = 0
    skipped_no_route = 0

    for entry in registry.get("datasets", []):
        path = dataset_dir / entry["path"]
        default_expert = entry.get("expert")

        if not path.exists():
            print(f"[WARN] Missing dataset: {path}")
            continue

        file_loaded = 0
        with path.open(encoding="utf-8") as f:
            for line_number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"[WARN] {path.name}:{line_number}: {e}")
                    continue

                prompt = extract_prompt(record).strip()
                response = extract_response(record, text_key=text_key).strip()

                if not prompt and not response:
                    skipped_no_text += 1
                    continue
                if not response:
                    response = prompt
                if not prompt:
                    prompt = response

                route_ids = []
                # Реестр — главный источник истины для домена файла.
                if default_expert:
                    mapped = map_route(default_expert, expert_names)
                    if mapped is not None:
                        route_ids.append(name_to_id[mapped])
                else:
                    raw_routes = record.get("route") or []
                    if isinstance(raw_routes, str):
                        raw_routes = [raw_routes]
                    for route in raw_routes:
                        mapped = map_route(route, expert_names)
                        if mapped is not None:
                            rid = name_to_id[mapped]
                            if rid not in route_ids:
                                route_ids.append(rid)

                if not route_ids:
                    skipped_no_route += 1
                    continue

                examples.append({
                    "prompt": prompt,
                    "response": response,
                    "route_ids": route_ids,
                })
                file_loaded += 1
                for rid in route_ids:
                    loaded_by_domain[domain_names[rid]] += 1

        if verbose:
            print(f"  {path.name:<24} -> {file_loaded:4d} examples")

    if verbose:
        print(
            f"Total loaded: {len(examples)} "
            f"(skipped no_text={skipped_no_text}, no_route={skipped_no_route})"
        )
        empty = [name for name in domain_names if loaded_by_domain[name] == 0]
        if empty:
            print(f"[WARN] Domains with 0 examples: {empty}")

    return examples

