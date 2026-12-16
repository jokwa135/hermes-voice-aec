"""Local dashboard routes for Hermes Voice AEC & Denoise.

Mounted automatically by Hermes Desktop's dashboard at
``/api/plugins/hermes-voice-aec/``. Provides:
  - ``GET /status``: platform info, RNNoise v0.2 asset availability, and
    whether Windows WASAPI system-loopback AEC flags are configured in
    ``desktop.electron_flags`` of the root Hermes ``config.yaml``.
  - ``GET /rnnoise-v02``: serves the local 1.44 MB RNNoise v0.2 WASM binary
    (base64) so the Desktop plugin can upgrade from its built-in compact
    RNNoise v0.1 fallback without any external network call.
  - ``POST /enable-loopback-flag`` / ``POST /disable-loopback-flag``: safely
    add or remove the Chromium loopback AEC feature flag in root
    ``config.yaml`` under ``desktop.electron_flags``.
"""

from __future__ import annotations

import base64
import hashlib
import os
from pathlib import Path
import sys
from typing import Any

from fastapi import APIRouter
import yaml

PLUGIN_NAME = "hermes-voice-aec"
VERSION = "1.0.0"

AEC_FEATURES = (
    "ChromeWideEchoCancellation",
    "SystemLoopbackAsAecReference:forced_on/true",
)

_PLUGIN_ROOT = Path(__file__).resolve().parent.parent
_RNNOISE_V02_WASM = _PLUGIN_ROOT / "assets" / "rnnoise-v02.wasm"

_cached_v02_payload: dict[str, Any] | None = None

router = APIRouter()


def _resolve_root_config_path() -> Path:
    """Return the root HERMES_HOME config.yaml read by Electron main at startup."""
    try:
        from hermes_constants import get_default_hermes_root

        return Path(get_default_hermes_root()) / "config.yaml"
    except Exception:
        pass

    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return Path(local_app_data) / "hermes" / "config.yaml"

    env_home = os.environ.get("HERMES_HOME")
    if env_home:
        candidate = Path(env_home)
        # If running inside a named profile (<root>/profiles/<name>), walk up to root.
        if candidate.parent.name == "profiles":
            return candidate.parent.parent / "config.yaml"
        return candidate / "config.yaml"

    return Path.home() / ".hermes" / "config.yaml"


def _read_yaml_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    raw = path.read_text(encoding="utf-8")
    loaded = yaml.safe_load(raw)
    return loaded if isinstance(loaded, dict) else {}


def _extract_flags(cfg: dict[str, Any]) -> list[str]:
    desktop = cfg.get("desktop")
    if not isinstance(desktop, dict):
        return []
    flags = desktop.get("electron_flags")
    if isinstance(flags, list):
        return [str(f).strip() for f in flags if str(f).strip()]
    if isinstance(flags, str) and flags.strip():
        return [part for part in flags.strip().split() if part]
    return []


def _parse_enable_features(flags: list[str]) -> tuple[int | None, list[str]]:
    for idx, flag in enumerate(flags):
        if flag.startswith("--enable-features="):
            raw = flag[len("--enable-features=") :]
            tokens = [t.strip() for t in raw.split(",") if t.strip()]
            return idx, tokens
    return None, []


def has_loopback_flags(flags: list[str]) -> bool:
    _, tokens = _parse_enable_features(flags)
    token_set = set(tokens)
    return all(feat in token_set for feat in AEC_FEATURES)


class _HermesIndentDumper(yaml.SafeDumper):
    """Emit 4-space list items under 2-space mapping keys (required by Hermes Desktop's launch reader)."""

    def increase_indent(self, flow: bool = False, indentless: bool = False):
        return super().increase_indent(flow, False)


def apply_loopback_flags(config_path: Path, enable: bool) -> dict[str, Any]:
    cfg = _read_yaml_dict(config_path)
    desktop = cfg.get("desktop")
    if not isinstance(desktop, dict):
        desktop = {}
        cfg["desktop"] = desktop

    flags = _extract_flags(cfg)
    idx, tokens = _parse_enable_features(flags)

    if enable:
        for feat in AEC_FEATURES:
            if feat not in tokens:
                tokens.append(feat)
        merged = f"--enable-features={','.join(tokens)}"
        if idx is None:
            flags.append(merged)
        else:
            flags[idx] = merged
    else:
        remaining = [t for t in tokens if t not in AEC_FEATURES]
        if idx is not None:
            if remaining:
                flags[idx] = f"--enable-features={','.join(remaining)}"
            else:
                flags.pop(idx)

    if flags:
        desktop["electron_flags"] = flags
    elif "electron_flags" in desktop:
        del desktop["electron_flags"]

    config_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = config_path.with_suffix(".yaml.tmp")
    tmp_path.write_text(
        yaml.dump(cfg, Dumper=_HermesIndentDumper, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    os.replace(tmp_path, config_path)

    return {
        "ok": True,
        "enabled": has_loopback_flags(flags),
        "electron_flags": flags,
        "restart_required": True,
    }


@router.get("/status")
async def get_status() -> dict[str, Any]:
    config_path = _resolve_root_config_path()
    flags = _extract_flags(_read_yaml_dict(config_path))
    return {
        "ok": True,
        "plugin": PLUGIN_NAME,
        "version": VERSION,
        "platform": sys.platform,
        "loopback_flag_configured": has_loopback_flags(flags),
        "rnnoise_v02_available": _RNNOISE_V02_WASM.is_file(),
    }


@router.get("/rnnoise-v02")
async def get_rnnoise_v02() -> dict[str, Any]:
    global _cached_v02_payload
    if _cached_v02_payload is not None:
        return _cached_v02_payload

    if not _RNNOISE_V02_WASM.is_file():
        return {"ok": False, "error": "missing_asset", "message": "rnnoise-v02.wasm not found"}

    raw = _RNNOISE_V02_WASM.read_bytes()
    _cached_v02_payload = {
        "ok": True,
        "version": "0.2",
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "wasm_base64": base64.b64encode(raw).decode("ascii"),
    }
    return _cached_v02_payload


@router.post("/enable-loopback-flag")
async def enable_loopback_flag() -> dict[str, Any]:
    config_path = _resolve_root_config_path()
    return apply_loopback_flags(config_path, enable=True)


@router.post("/disable-loopback-flag")
async def disable_loopback_flag() -> dict[str, Any]:
    config_path = _resolve_root_config_path()
    return apply_loopback_flags(config_path, enable=False)
