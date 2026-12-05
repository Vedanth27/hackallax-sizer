"""Load the single YAML input file and apply dotted-key overrides."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

# Unit conversions to SI
PSI = 6894.757293168
GAL = 3.785411784e-3
MM = 1e-3
UM = 1e-6
INCH = 0.0254


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key, value in (overrides or {}).items():
        set_path(cfg, key, value)
    return cfg


def get_path(cfg: dict, dotted: str) -> Any:
    node = cfg
    for part in dotted.split("."):
        node = node[part]
    return node


def set_path(cfg: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        if part not in node:
            raise KeyError(f"Unknown config key '{dotted}' (no '{part}')")
        node = node[part]
    if parts[-1] not in node:
        raise KeyError(f"Unknown config key '{dotted}'")
    node[parts[-1]] = value


def with_overrides(cfg: dict, overrides: dict[str, Any]) -> dict:
    new = copy.deepcopy(cfg)
    for key, value in overrides.items():
        set_path(new, key, value)
    return new


def parse_cli_value(text: str) -> Any:
    """Parse '--set key=value' values with YAML rules (numbers, bools, lists)."""
    return yaml.safe_load(text)


def section_hash(*sections: Any) -> str:
    """Stable hash of config sections, used to cache expensive sub-models."""
    blob = json.dumps(sections, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]
