from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Dict, Any

import numpy as np

MAGIC = b"RUTYBIN1"
HEADER_LEN = struct.Struct("<I")
ALIGN = 64
FORMAT = "ruty-binary-v1"


def is_binary_file(path: Path) -> bool:
    try:
        with Path(path).open("rb") as f:
            return f.read(len(MAGIC)) == MAGIC
    except OSError:
        return False


def save_binary(path: Path, arrays: Dict[str, np.ndarray], metadata: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    prepared: Dict[str, np.ndarray] = {}
    index: Dict[str, dict] = {}
    offset = 0

    for name, value in arrays.items():
        array = np.ascontiguousarray(value)
        if array.dtype.hasobject:
            raise TypeError(f"Object arrays are not supported: {name}")
        offset = (offset + ALIGN - 1) // ALIGN * ALIGN
        index[name] = {
            "dtype": array.dtype.str,
            "shape": list(array.shape),
            "offset": offset,
            "nbytes": int(array.nbytes),
        }
        prepared[name] = array
        offset += int(array.nbytes)

    header = {
        "format": FORMAT,
        "metadata": metadata,
        "arrays": index,
    }
    header_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    prefix_len = len(MAGIC) + HEADER_LEN.size
    header_bytes += b" " * ((-(prefix_len + len(header_bytes))) % ALIGN)
    data_start = prefix_len + len(header_bytes)

    with path.open("wb") as f:
        f.write(MAGIC)
        f.write(HEADER_LEN.pack(len(header_bytes)))
        f.write(header_bytes)
        for name, array in sorted(prepared.items(), key=lambda item: index[item[0]]["offset"]):
            f.seek(data_start + index[name]["offset"])
            f.write(array.tobytes(order="C"))


class BinaryModelReader:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        with self.path.open("rb") as f:
            magic = f.read(len(MAGIC))
            if magic != MAGIC:
                raise ValueError(f"Not a Ruty binary file: {self.path}")
            header_len = HEADER_LEN.unpack(f.read(HEADER_LEN.size))[0]
            header_bytes = f.read(header_len)

        header = json.loads(header_bytes.decode("utf-8"))
        if header.get("format") != FORMAT:
            raise ValueError(f"Unsupported Ruty binary format: {header.get('format')}")

        self.metadata: Dict[str, Any] = header.get("metadata", {})
        self._index: Dict[str, dict] = header.get("arrays", {})
        self.data_start = len(MAGIC) + HEADER_LEN.size + header_len
        self.files = list(self._index.keys())
        self._cache: Dict[str, np.ndarray] = {}

    def __getitem__(self, name: str) -> np.ndarray:
        if name in self._cache:
            return self._cache[name]
        if name not in self._index:
            raise KeyError(name)

        info = self._index[name]
        dtype = np.dtype(info["dtype"])
        shape = tuple(info["shape"])
        if int(info.get("nbytes", 0)) == 0:
            array: np.ndarray = np.zeros(shape, dtype=dtype)
        else:
            array = np.memmap(
                self.path,
                dtype=dtype,
                mode="r",
                offset=self.data_start + int(info["offset"]),
                shape=shape,
            )
        self._cache[name] = array
        return array

    def close(self) -> None:
        self._cache.clear()
