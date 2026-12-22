# Copyright (c) 2023 Simula Research Laboratory
# SPDX-License-Identifier: GPL-3.0-or-later

import importlib

__all__ = [
    "convert_mesh",
    "preprocessing",
    "preprocessing_common",
    "generate_solid_probe",
]


def __getattr__(name):
    # Import submodules on first use, so that convert_mesh imports without vmtk and dolfin
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
