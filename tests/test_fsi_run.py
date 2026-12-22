# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
import argparse
import json
from pathlib import Path

import pytest

from vasp.postprocessing.fsi_run import add_run_arguments, add_time_arguments, read_parameters, resolve_run_paths


def parse(*args: str):
    parser = argparse.ArgumentParser()
    add_run_arguments(parser)
    return resolve_run_paths(parser.parse_args(args))


def test_run_paths():
    paths = parse("--folder", "run")
    assert paths.inputs == [Path("run/fsi.vtkhdf")]
    assert paths.parameters == Path("run/parameters.json") and paths.output == Path("run/postprocessing")
    # Without --folder, the defaults are next to the first input
    paths = parse("--input", "a/1.vtkhdf", "b/2.vtkhdf", "--output", "out")
    assert paths.inputs == [Path("a/1.vtkhdf"), Path("b/2.vtkhdf")]
    assert paths.parameters == Path("a/parameters.json") and paths.output == Path("out")
    with pytest.raises(SystemExit):
        parse()


def test_read_parameters(tmp_path):
    data = {"rho_f": 1025.0, "mu_f": 3.5e-3, "cell_tags": {"fluid": 1, "solid": 2},
            "facet_tags": {"inlet": 2, "outlets": [3], "fsi": 22},
            "solid_materials": [{"cell_tag": 2, "model": "StVenantKirchhoff", "rho_s": 1e3, "mu_s": 3e5,
                                 "lambda_s": 3e6}]}
    path = tmp_path / "parameters.json"
    path.write_text(json.dumps(data))
    prm = read_parameters(path)
    assert prm.mu_f == 3.5e-3 and prm.fluid_tag == 1 and prm.solid_tags == [2]
    del data["mu_f"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="mu_f"):
        read_parameters(path)

    # Without solid_materials, the solid is the "solid" cell tag, if there is one
    data["mu_f"] = 3.5e-3
    del data["solid_materials"]
    path.write_text(json.dumps(data))
    assert read_parameters(path).solid_tags == [2]
    del data["cell_tags"]["solid"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="neither solid_materials nor a 'solid' cell tag"):
        read_parameters(path).solid_tags


def test_time_arguments():
    parser = argparse.ArgumentParser()
    add_time_arguments(parser)
    args = parser.parse_args(["-st", "0.1", "--end-time", "0.2"])
    assert (args.start_time, args.end_time, args.stride) == (0.1, 0.2, 1)


@pytest.mark.parametrize("args", [["--stride", "0"], ["--stride", "-2"], ["--stride", "1.5"],
                                  ["-st", "0.2", "-et", "0.1"], ["-et", "0.1", "--start-time", "0.2"]])
def test_time_arguments_refused(args, capsys):
    parser = argparse.ArgumentParser()
    add_time_arguments(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(args)
    err = capsys.readouterr().err
    assert "must be a positive integer" in err or "is after the end time" in err
