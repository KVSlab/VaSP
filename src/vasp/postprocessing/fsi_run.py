# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""The run folder that the FEniCSx (``vaspx-*``) post-processing tools read: io4dolfinx VTKHDF output and
``parameters.json``. Pure Python, so that the h5py tools can use it without dolfinx.

Default layout: ``<run>/fsi.vtkhdf`` and ``<run>/parameters.json``, with output in ``<run>/postprocessing/``.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

INPUT_NAME = "fsi.vtkhdf"
PARAMETERS_NAME = "parameters.json"
OUTPUT_NAME = "postprocessing"


@dataclass
class RunParameters:
    """What post-processing needs that the VTKHDF output doesn't hold. See the docs for the schema."""

    rho_f: float
    mu_f: float
    cell_tags: dict[str, int]
    facet_tags: dict[str, Any]
    solid_materials: list[dict[str, Any]] = field(default_factory=list)

    @property
    def fluid_tag(self) -> int:
        return int(self.cell_tags["fluid"])

    @property
    def solid_tags(self) -> list[int]:
        """The solid cell tags: one per material, or the ``solid`` cell tag if no materials are given."""
        if self.solid_materials:
            return [int(m["cell_tag"]) for m in self.solid_materials]
        if "solid" not in self.cell_tags:
            raise ValueError("The run parameters give neither solid_materials nor a 'solid' cell tag in cell_tags, "
                             "so the solid cells are unknown")
        return [int(self.cell_tags["solid"])]


def read_parameters(path: str | Path) -> RunParameters:
    data = json.loads(Path(path).read_text())
    missing = [key for key in ("rho_f", "mu_f", "cell_tags", "facet_tags") if key not in data]
    if missing:
        raise ValueError(f"{path} lacks {', '.join(missing)}")
    if "fluid" not in data["cell_tags"]:
        raise ValueError(f"{path}: cell_tags has no 'fluid'")
    known = {"rho_f", "mu_f", "cell_tags", "facet_tags", "solid_materials"}
    return RunParameters(**{key: value for key, value in data.items() if key in known})


@dataclass
class RunPaths:
    inputs: list[Path]
    parameters: Path
    output: Path


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    """The run-folder options every ``vaspx-*`` tool takes."""
    parser.add_argument("--folder", type=Path,
                        help=f"run folder with {INPUT_NAME} and {PARAMETERS_NAME}; output goes to its "
                             f"{OUTPUT_NAME}/")
    parser.add_argument("--input", type=Path, nargs="+",
                        help=f"VTKHDF files in time order, for a restarted run (default <folder>/{INPUT_NAME}). "
                             "Where two overlap in time, the later file takes over from its first step")
    parser.add_argument("--parameters", type=Path, help=f"default <folder>/{PARAMETERS_NAME}")
    parser.add_argument("--output", type=Path, help=f"output folder (default <folder>/{OUTPUT_NAME})")


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, not '{text}'")
    return value


class _TimeWindowAction(argparse.Action):
    """Stores -st or -et, and fails once both are given with the start after the end."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        start, end = getattr(namespace, "start_time", None), getattr(namespace, "end_time", None)
        if start is not None and end is not None and start > end:
            parser.error(f"the start time (-st) {start:g} is after the end time (-et) {end:g}")


def add_time_arguments(parser: argparse.ArgumentParser) -> None:
    """The time-window options: ``args.start_time``, ``args.end_time`` (both included) and ``args.stride``."""
    parser.add_argument("-st", "--start-time", type=float, action=_TimeWindowAction,
                        help="first time to include (default: the first step)")
    parser.add_argument("-et", "--end-time", type=float, action=_TimeWindowAction,
                        help="last time to include (default: the last step)")
    parser.add_argument("--stride", type=_positive_int, default=1, help="use every stride-th step of the window")


def resolve_run_paths(args: argparse.Namespace) -> RunPaths:
    """Paths from :py:func:`add_run_arguments`. Without ``--folder``, it is the folder of the first input."""
    if args.folder is None and not args.input:
        raise SystemExit("give --folder or --input")
    folder = args.folder if args.folder is not None else args.input[0].parent
    inputs = list(args.input) if args.input else [folder / INPUT_NAME]
    return RunPaths(inputs=inputs,
                    parameters=args.parameters or folder / PARAMETERS_NAME,
                    output=args.output or folder / OUTPUT_NAME)
