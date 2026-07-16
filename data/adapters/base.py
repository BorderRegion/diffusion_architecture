from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class AdapterResult:
    adapter: str
    manifest_path: Path
    samples: int
    rejected: int
    content_hash: str
    license_ledger_path: Path | None = None


class SourceAdapter(Protocol):
    name: str

    def prepare(self) -> AdapterResult:
        """Convert a source into the unified P2 manifest format."""
