from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class DatasetFile:
    path: Path
    rel_path: str
    sha256: str

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def stem(self) -> str:
        return self.path.stem


def discover_dataset_files(dataset_dir: Path) -> List[DatasetFile]:
    """Рекурсивно находит .jsonl и удаляет одинаковые файлы по содержимому."""
    dataset_dir = Path(dataset_dir)
    paths = sorted(
        dataset_dir.rglob("*.jsonl"),
        key=lambda p: p.relative_to(dataset_dir).as_posix(),
    )

    seen_hashes = set()
    result: List[DatasetFile] = []
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        result.append(
            DatasetFile(
                path=path,
                rel_path=path.relative_to(dataset_dir).as_posix(),
                sha256=digest,
            )
        )
    return result
