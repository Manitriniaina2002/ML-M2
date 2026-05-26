from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ArtifactSummary:
    name: str
    path: str
    exists: bool
