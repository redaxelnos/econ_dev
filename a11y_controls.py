"""Thin compatibility shim delegating ``a11y_controls`` to ``ev_grid_shared.a11y_controls``."""

from __future__ import annotations

from typing import Any

from ev_grid_shared import a11y_controls as _impl

st = _impl.st


class _LazyCenterLookup:
    def __init__(self, resolver: Any) -> None:
        self._resolver, self._last = resolver, None

    def __contains__(self, key: Any) -> bool:
        self._last = self._resolver(key)
        return self._last is not None

    def __getitem__(self, _key: Any) -> Any:
        return self._last


def render_synced_selectbox(*args: Any, **kwargs: Any) -> Any:
    if callable(kwargs.get("center_lookup")):
        kwargs = {**kwargs, "center_lookup": _LazyCenterLookup(kwargs["center_lookup"])}
    elif len(args) >= 8 and callable(args[7]):
        args = (*args[:7], _LazyCenterLookup(args[7]), *args[8:])
    return _impl.render_synced_selectbox(*args, **kwargs)


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))
