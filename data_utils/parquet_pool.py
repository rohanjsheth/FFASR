"""Random access to audio rows in parquet files, one row group at a time.

`load_dataset("parquet")` converts every file into an arrow cache before returning, and
its memory grows with the size of the dataset. A noise pool is only ever read a few rows
at a time, so this reads the file footers and the small `source` column up front and
then, per lookup, only the row group holding that row. No cache copy, no full buffer.
"""

from __future__ import annotations

import glob
import os
from bisect import bisect_right
from typing import Any, Sequence

import numpy as np
import pyarrow.parquet as pq


class ParquetAudioPool:
    """Rows look like a `datasets` row with Audio(decode=False): {"audio": {"bytes", "path"}, "source"}."""

    def __init__(self, pattern: str) -> None:
        paths = sorted(glob.glob(pattern))
        if not paths:
            raise FileNotFoundError(f"No parquet files match {pattern!r}")
        self._paths = paths
        self._groups: list[tuple[int, int]] = []  # (file index, row group index)
        starts: list[int] = []
        sources: list[np.ndarray] = []
        total = 0
        for file_index, path in enumerate(paths):
            handle = pq.ParquetFile(path)
            names = handle.schema_arrow.names
            if "audio" not in names or "source" not in names:
                raise ValueError(f"{path} needs audio and source columns, has {names}")
            for group in range(handle.metadata.num_row_groups):
                self._groups.append((file_index, group))
                starts.append(total)
                total += handle.metadata.row_group(group).num_rows
            sources.append(handle.read(columns=["source"]).column("source").to_numpy(zero_copy_only=False))
            handle.close()
        self._starts = starts
        self._length = total
        self._sources = np.concatenate(sources).astype(str)
        self._reset_handles()

    def _reset_handles(self) -> None:
        # Opened lazily per process: DataLoader workers must not share file handles.
        self._pid = os.getpid()
        self._files: dict[int, pq.ParquetFile] = {}
        self._cached_group = -1
        self._cached_rows: list[dict[str, Any]] = []

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_files"] = {}
        state["_cached_group"] = -1
        state["_cached_rows"] = []
        return state

    def __len__(self) -> int:
        return self._length

    @property
    def column_names(self) -> list[str]:
        return ["audio", "source"]

    def __getitem__(self, key: int | str) -> Any:
        if isinstance(key, str):
            if key != "source":
                raise KeyError(key)
            return self._sources
        index = int(key)
        if not 0 <= index < self._length:
            raise IndexError(index)
        if self._pid != os.getpid():
            self._reset_handles()
        group = bisect_right(self._starts, index) - 1
        if group != self._cached_group:
            file_index, row_group = self._groups[group]
            handle = self._files.get(file_index)
            if handle is None:
                handle = self._files[file_index] = pq.ParquetFile(self._paths[file_index])
            self._cached_rows = handle.read_row_group(row_group, columns=["audio"]).column("audio").to_pylist()
            self._cached_group = group
        audio = self._cached_rows[index - self._starts[group]]
        return {"audio": audio, "source": str(self._sources[index])}


class ConcatPool:
    """Concatenation of row-indexable pools (HF datasets or ParquetAudioPool), no copying."""

    def __init__(self, pools: Sequence[Any]) -> None:
        self._pools = list(pools)
        self._starts = np.cumsum([0] + [len(pool) for pool in self._pools[:-1]]).tolist()
        self._length = sum(len(pool) for pool in self._pools)
        self._sources = np.concatenate([np.asarray(pool["source"]).astype(str) for pool in self._pools])

    def __len__(self) -> int:
        return self._length

    @property
    def column_names(self) -> list[str]:
        return ["audio", "source"]

    def __getitem__(self, key: int | str) -> Any:
        if isinstance(key, str):
            if key != "source":
                raise KeyError(key)
            return self._sources
        index = int(key)
        if not 0 <= index < self._length:
            raise IndexError(index)
        part = bisect_right(self._starts, index) - 1
        row = self._pools[part][index - self._starts[part]]
        return {"audio": row["audio"], "source": str(self._sources[index])}
