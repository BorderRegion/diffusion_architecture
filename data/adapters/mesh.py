from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from data.adapters.base import AdapterResult


@dataclass
class MeshAdapter:
    """Placeholder for licensed OBJ/glTF/IFC geometry sources.

    Real mesh data must pass: mesh repair, watertight surface, normalization,
    voxelization, wall thickening, connectivity repair, semantic inference, and
    Minecraft block mapping. License metadata is mandatory before training use.
    """

    source_dir: Path
    out_dir: Path
    version: str
    name: str = "mesh"

    def prepare(self) -> AdapterResult:
        raise NotImplementedError("mesh adapter requires licensed source data and conversion pipeline")
