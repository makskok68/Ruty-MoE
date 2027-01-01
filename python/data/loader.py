from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from python.data.discovery import DatasetFile, discover_dataset_files
from python.data.registry import ThemeSpec, parse_registry

MAX_EXAMPLES_PER_EXPERT = 300


@dataclass
class DatasetBundle:
    examples: List[dict]
    expert_names: List[str]
    themes: Dict[str, List[str]]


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


def _select_files(spec: ThemeSpec, files: List[DatasetFile]) -> List[DatasetFile]:
    selected: List[DatasetFile] = []

    for selector in spec.selectors:
        if selector == "all":
            prefix = spec.theme.strip("/") + "/"
            in_theme_dir = [f for f in files if f.rel_path.startswith(prefix)]
            if in_theme_dir:
                selected.extend(in_theme_dir)
                continue
            root_files = [f for f in files if "/" not in f.rel_path]
            if root_files:
                selected.extend(root_files)
                continue
            print(f"  [WARN] Theme '{spec.theme}': 'all' matched no files")
            continue

        selector = selector.replace("\\", "/")
        exact = [f for f in files if f.rel_path == selector]
        if exact:
            selected.extend(exact)
            continue

        by_name = [f for f in files if f.name == selector or f.stem == selector]
        if by_name:
            selected.extend(by_name)
            continue

        print(f"  [WARN] Theme '{spec.theme}': selector '{selector}' matched no files")

    unique: List[DatasetFile] = []
    seen = set()
    for file in selected:
        if file.rel_path not in seen:
            seen.add(file.rel_path)
            unique.append(file)
    return unique


def _groups_from_discovery(files: List[DatasetFile]) -> Dict[str, List[DatasetFile]]:
    groups: Dict[str, List[DatasetFile]] = {}
    seen_stems = set()

    for file in files:
        theme = file.stem
        if theme in seen_stems:
            theme = f"{theme}__{file.sha256[:8]}"
        seen_stems.add(file.stem)
        groups.setdefault(theme, []).append(file)

    return groups


def _groups_from_specs(
    specs: List[ThemeSpec],
    files: List[DatasetFile],
) -> Dict[str, List[DatasetFile]]:
    groups: Dict[str, List[DatasetFile]] = {}

    for spec in specs:
        selected = _select_files(spec, files)
        if not selected:
            print(f"  [WARN] Theme '{spec.theme}' has no dataset files")
            continue
        groups.setdefault(spec.theme, []).extend(selected)

    for theme, theme_files in groups.items():
        unique: List[DatasetFile] = []
        seen = set()
        for file in theme_files:
            if file.rel_path not in seen:
                seen.add(file.rel_path)
                unique.append(file)
        groups[theme] = unique

    return groups


def _load_theme_examples(
    theme: str,
    files: List[DatasetFile],
) -> Tuple[List[dict], int]:
    examples: List[dict] = []
    skipped = 0

    for file in files:
        file_count = 0
        with file.path.open("r", encoding="utf-8") as f:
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
                    skipped += 1
                    continue

                examples.append({"prompt": prompt, "text": response})
                file_count += 1

        print(f"  {file.rel_path:<40} -> {file_count:4d} examples")

    return examples, skipped


def load_dataset(dataset_dir: Path) -> DatasetBundle:
    dataset_dir = Path(dataset_dir)
    files = discover_dataset_files(dataset_dir)
    specs = parse_registry(dataset_dir / "registry.json")

    if specs is None:
        groups = _groups_from_discovery(files)
    else:
        groups = _groups_from_specs(specs, files)

    all_examples: List[dict] = []
    expert_names: List[str] = []
    themes: Dict[str, List[str]] = {}
    skipped = 0
    used_expert_names = set()

    for theme, theme_files in groups.items():
        theme_examples, theme_skipped = _load_theme_examples(theme, theme_files)
        skipped += theme_skipped

        if not theme_examples:
            print(f"  [WARN] Theme '{theme}' has 0 examples")
            continue

        chunks = [
            theme_examples[i : i + MAX_EXAMPLES_PER_EXPERT]
            for i in range(0, len(theme_examples), MAX_EXAMPLES_PER_EXPERT)
        ]

        theme_experts: List[str] = []
        for chunk_id, chunk in enumerate(chunks):
            base_name = theme if chunk_id == 0 else f"{theme}__part_{chunk_id:02d}"
            expert_name = base_name
            suffix = 1
            while expert_name in used_expert_names:
                expert_name = f"{base_name}__{suffix:02d}"
                suffix += 1

            used_expert_names.add(expert_name)
            expert_names.append(expert_name)
            theme_experts.append(expert_name)

            for example in chunk:
                example["route"] = [expert_name]
                all_examples.append(example)

        themes[theme] = theme_experts
        print(
            f"  Theme {theme:<24} -> {len(theme_examples):4d} examples, "
            f"{len(theme_experts)} expert(s)"
        )

    print(f"Total loaded: {len(all_examples)} (skipped no_text={skipped})")
    return DatasetBundle(
        examples=all_examples,
        expert_names=expert_names,
        themes=themes,
    )
