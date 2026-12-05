"""Drivetrain stage: gearbox + generator + load resistor.

Contract (see sizer/interfaces.py):

    def evaluate(shaft: TurbineShaftModel, cfg: dict) -> DrivetrainResult

`cfg` is the FULL config; your settings live under cfg["drivetrain"].
Select the implementation with `drivetrain.model` in config.yaml:
  - a built-in name below, or
  - "package.module:function" for any external implementation.
"""
from __future__ import annotations

import importlib
from typing import Callable

from sizer.interfaces import DrivetrainResult, TurbineShaftModel

BUILTIN = {
    "fixed_speed": "sizer.drivetrain.fixed_speed:evaluate",
    "pmdc_placeholder": "sizer.drivetrain.pmdc_placeholder:evaluate",
}


def resolve(model: str) -> Callable[[TurbineShaftModel, dict], DrivetrainResult]:
    target = BUILTIN.get(model, model)
    if ":" not in target:
        raise ValueError(f"drivetrain.model '{model}' is not built-in ({list(BUILTIN)}) or 'module:function'")
    module_name, func_name = target.split(":", 1)
    return getattr(importlib.import_module(module_name), func_name)


def evaluate(shaft: TurbineShaftModel, cfg: dict) -> DrivetrainResult:
    return resolve(cfg["drivetrain"]["model"])(shaft, cfg)
