"""Hermes Voice AEC & Denoise plugin.

Keep ``register`` import-light and network-free so ``hermes plugins doctor``
passes cleanly. The Desktop frontend runs in ``desktop/plugin.js`` and the
optional local helper routes live in ``dashboard/plugin_api.py``.
"""

from __future__ import annotations

__all__ = ["register"]


def register(ctx) -> None:
    """Register the plugin cleanly with no side effects."""
    del ctx
