from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from data.adapters.base import AdapterResult


@dataclass
class OsmAdapter:
    """Optional OSM footprint adapter placeholder."""

    source_path: Path
    out_dir: Path
    version: str
    name: str = "osm"

    def prepare(self) -> AdapterResult:
        raise NotImplementedError("OSM adapter is optional and not enabled for formal training yet")
