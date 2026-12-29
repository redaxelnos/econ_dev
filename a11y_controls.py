"""Thin compatibility shim delegating ``a11y_controls`` to ``ev_grid_shared.a11y_controls``."""

from __future__ import annotations

from typing import Any

from ev_grid_shared import a11y_controls as _impl

st = _impl.st


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))
