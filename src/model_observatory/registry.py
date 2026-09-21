"""Registry entry point.

Importing this module registers the observatory's Inspect extensions. It is named
in `pyproject.toml` under `[project.entry-points.inspect_ai]`, which is how the
`inspect` CLI discovers them without the task file having to import anything.
"""

from __future__ import annotations

from model_observatory.manual_provider import manual  # noqa: F401

__all__ = ["manual"]
