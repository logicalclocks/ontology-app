# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The alias store's fake feature store (:mod:`auto_ontology.hopsworks.tests.
alias_fakes`) with what the documents store asks of it besides: a filtered
read of a group from the vector database, a nearest-neighbour search with a
filter, and SQL with ``WHERE`` and timestamps; and fakes of the project's
files, of the dataset API that serves them and of an embedding model."""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
import sys
import types
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from auto_ontology.documents.reader import MAX_BYTES
from auto_ontology.documents.sources import DatasetFiles, FileInfo, Keep, too_large
from auto_ontology.hopsworks.tests import alias_fakes


@dataclass(frozen=True)
class In:
    """The values an ``isin`` filter lets through."""

    values: tuple[Any, ...]


class Feature(alias_fakes.Feature):
    def __eq__(self, value: object) -> Any:  # type: ignore[override]
        return (self.name, value)

    __hash__ = object.__hash__

    def isin(self, values: Any) -> tuple[str, In]:
        return (self.name, In(tuple(values)))


class Query:
    def __init__(self, group: FeatureGroup) -> None:
        self._group = group
        self._condition: tuple[str, Any] | None = None

    def filter(self, condition: tuple[str, Any]) -> Query:
        self._condition = condition
        return self

    def read(self, online: bool, dataframe_type: str) -> pd.DataFrame:
        frame = self._group.read(online=online, dataframe_type=dataframe_type)
        if self._condition is not None:
            name, value = self._condition
            if isinstance(value, In):
                frame = frame[frame[name].isin(value.values)]
            else:
                frame = frame[frame[name] == value]
        return frame.reset_index(drop=True)


class FeatureGroup(alias_fakes.FeatureGroup):
    """A group as hsfs hands it out: one ``get_or_create_feature_group``
    made is not saved, and the feature store does not know it, until its
    first insert."""

    def __init__(self, *args: Any, embedding_index: Any = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.embedding_index = embedding_index
        self.searches: list[dict[str, Any]] = []
        self.saved = False

    def insert(self, frame: pd.DataFrame, **kwargs: Any) -> None:  # type: ignore[override]
        super().insert(frame, **kwargs)
        self.saved = True

    def get_feature(self, name: str) -> Feature:
        assert name in {f.name for f in self.features}, name
        return Feature(name, "string")

    def select_all(self) -> Query:
        return Query(self)

    def find_neighbors(  # type: ignore[override]
        self, vector: list[float], k: int, filter: Any = None
    ) -> list[tuple[float, list[Any]]]:
        """The ``k`` rows whose embedding is nearest ``vector`` by cosine,
        nearest first, each with the distance hsfs makes of OpenSearch's
        score for a cosine index, ``(1 + cos) / 2``: ``1 / score - 1``."""
        assert self.embedding_index is not None
        self.searches.append({"k": k, "filter": filter})
        names = [f.name for f in self.features]
        found = []
        for row in self.frame.to_dict("records"):
            if filter is not None and row[filter[0]] != filter[1]:
                continue
            score = (1 + cosine(vector, row["embedding"])) / 2
            distance = 1 / score - 1 if score else math.inf
            found.append((distance, [row[n] for n in names]))
        found.sort(key=lambda hit: hit[0])
        return found[:k]


def vector_count(group: FeatureGroup) -> int:
    """The rows the vector database holds for ``group``, failing as hsfs's
    count does on a group not saved yet."""
    if not group.saved:
        raise TypeError("unsupported operand type(s) for +: 'NoneType' and 'str'")
    return len(group.frame)


class FeatureStore(alias_fakes.FeatureStore):
    def get_or_create_feature_group(self, **kwargs: Any) -> FeatureGroup:
        key = (kwargs["name"], kwargs["version"])
        if key not in self.groups:
            self.created.append(kwargs)
            group = FeatureGroup(
                kwargs["name"],
                kwargs["version"],
                kwargs["features"],
                kwargs["primary_key"],
                embedding_index=kwargs.get("embedding_index"),
            )
            group.description = kwargs.get("description")
            self.groups[key] = group
        return self.groups[key]

    def get_feature_group(self, name: str, version: int) -> FeatureGroup | None:
        found = super().get_feature_group(name, version)
        return found if found is None or getattr(found, "saved", True) else None

    def sql(self, query: str, dataframe_type: str, online: bool) -> pd.DataFrame:
        """The rows as the online table answers: a ``timestamp`` in whole
        seconds, the fraction cut, without a zone (UTC)."""
        assert online and dataframe_type == "pandas"
        self.queries.append(query)
        (table,) = re.findall(r"FROM `(\w+)_1`", query)
        group = self.groups[(table, 1)]
        with sqlite3.connect(":memory:") as connection:
            group.frame.to_sql(f"{group.name}_1", connection, index=False)
            times = [f.name for f in group.features if f.type == "timestamp"]
            frame = pd.read_sql_query(query, connection, parse_dates=times)
        for name in times:
            if name in frame:
                kept = pd.to_datetime(frame[name], utc=True).dt.floor("s")
                frame[name] = kept.dt.tz_convert(None)
        return frame


def cosine(a: Any, b: Any) -> float:
    dot = sum(float(x) * float(y) for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(float(x) ** 2 for x in a)) * math.sqrt(
        sum(float(y) ** 2 for y in b)
    )
    return dot / norm if norm else 0.0


def embedding(text: str, dimension: int = 16) -> list[float]:
    """A deterministic unit vector for ``text``: words that hash to the same
    axis pull two texts together."""
    vector = [0.0] * dimension
    for word in re.findall(r"\w+", text.lower()):
        axis = int(hashlib.sha256(word.encode()).hexdigest(), 16) % dimension
        vector[axis] += 1.0
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


@dataclass
class Embedder:
    dimension: int = 16
    texts: list[str] = field(default_factory=list)

    def __call__(self, texts: list[str]) -> list[list[float]]:
        self.texts += texts
        return [embedding(text, self.dimension) for text in texts]


@dataclass
class Files:
    """The project's files: path to bytes and modification time."""

    files: dict[str, tuple[bytes, datetime]] = field(default_factory=dict)
    reads: list[str] = field(default_factory=list)
    unlistable: set[str] = field(default_factory=set)

    def put(self, path: str, data: bytes, when: datetime | None = None) -> None:
        self.files[path] = (data, when or datetime(2026, 12, 1, tzinfo=UTC))

    def list(
        self,
        path: str,
        recursive: bool = True,
        limit: int | None = None,
        keep: Keep | None = None,
    ) -> list[FileInfo]:
        if path in self.unlistable:
            raise ConnectionError(f"listing {path} failed")
        found = [
            FileInfo(name, len(data), when)
            for name, (data, when) in sorted(self.files.items())
            if name == path
            or (
                name.startswith(path + "/")
                and (recursive or "/" not in name[len(path) + 1 :])
            )
        ]
        if keep is not None:
            found = [info for info in found if info.path == path or keep(info)]
        return found if limit is None else found[: limit + 1]

    def read(self, path: str, max_bytes: int = MAX_BYTES) -> bytes:
        self.reads.append(path)
        data = self.files[path][0]
        if len(data) > max_bytes:
            raise too_large(max_bytes)
        return data


class ApiError(Exception):
    """An error of the client as it raises one for an answer of the dataset
    API: by default its 400 with ``PATH_NOT_FOUND``'s code, for a path that
    holds nothing."""

    def __init__(self, path: str, status: int = 400, code: int = 110018) -> None:
        super().__init__(f"HTTP code: {status}, error code: {code}, path: {path}")
        self.response = SimpleNamespace(status_code=status)
        self.error_code = code


@dataclass
class Download:
    """A streamed download; ``taken`` counts the bytes read from it."""

    data: bytes
    taken: int = 0

    def __enter__(self) -> Download:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    @property
    def content(self) -> bytes:
        self.taken = len(self.data)
        return self.data

    def iter_content(self, chunk_size: int) -> Iterator[bytes]:
        for start in range(0, len(self.data), chunk_size):
            chunk = self.data[start : start + chunk_size]
            self.taken += len(chunk)
            yield chunk


@dataclass
class DatasetApi:
    """The dataset API of project ``sales`` over ``files``, as the client's
    ``_send_request`` answers it: a stat, a page of a listing and a streamed
    download. ``sizes`` are listed sizes other than the files' own,
    ``errors`` what a stat or listing of a path raises, and ``pages`` the
    path and offset of each page of a listing asked for."""

    files: Files
    sizes: dict[str, int] = field(default_factory=dict)
    errors: dict[str, Exception] = field(default_factory=dict)
    downloads: list[Download] = field(default_factory=list)
    pages: list[tuple[str, int]] = field(default_factory=list)
    _project_id: int = 119

    def _send_request(
        self,
        method: str,
        path_params: list[Any],
        query_params: dict[str, Any] | None = None,
        stream: bool = False,
    ) -> Any:
        assert method == "GET" and path_params[:3] == ["project", 119, "dataset"]
        if path_params[3:5] == ["download", "with_auth"]:
            (path,) = path_params[5:]
            assert stream and query_params == {"type": "DATASET"}
            if path not in self.files.files:
                raise ApiError(path)
            self.files.reads.append(path)
            self.downloads.append(Download(self.files.files[path][0]))
            return self.downloads[-1]
        (path,) = path_params[3:]
        if path in self.errors:
            raise self.errors[path]
        prefix = f"{path}/" if path else ""
        inside = [n for n in self.files.files if n == path or n.startswith(prefix)]
        if not inside:
            raise ApiError(path)
        if (query_params or {}).get("action") != "listing":
            return {"attributes": self._attributes(path)}
        children = sorted({f"{prefix}{n[len(prefix) :].split('/')[0]}" for n in inside})
        offset, limit = query_params["offset"], query_params["limit"]
        self.pages.append((path, offset))
        return {
            "count": len(children),
            "items": [
                {"attributes": self._attributes(child)}
                for child in children[offset : offset + limit]
            ],
        }

    def _attributes(self, path: str) -> dict[str, Any]:
        if path not in self.files.files:
            return {"path": f"/Projects/sales/{path}", "dir": True}
        data, when = self.files.files[path]
        return {
            "path": f"/Projects/sales/{path}",
            "dir": False,
            "size": self.sizes.get(path, len(data)),
            "modificationTime": int(when.timestamp() * 1000),
        }


def dataset_files(
    monkeypatch: pytest.MonkeyPatch, files: Files
) -> tuple[DatasetFiles, DatasetApi]:
    """The files of project ``sales`` through its dataset API faked over
    ``files``, as the client ``hopsworks_common`` hands it out."""
    api = DatasetApi(files)
    module = types.ModuleType("hopsworks_common")
    module.client = SimpleNamespace(_get_instance=lambda: api)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hopsworks_common", module)
    return DatasetFiles(SimpleNamespace(name="sales")), api
