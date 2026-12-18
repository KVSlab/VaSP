(overview:fenicsx)=

# FEniCSx post-processing (in development)

VaSP is being ported from legacy FEniCS (`dolfin` 2019.1) to FEniCSx (`dolfinx` 0.12). The FEniCSx tools are
named `vaspx-*`, so that they can be installed next to the legacy `vasp-*` tools while the port is in progress.
They need `dolfinx`, `scifem`, `fenicsx_compat` and `io4dolfinx`; the tools that only use `h5py` say so.

## The run folder

The simulation stage is outside VaSP: the FEniCSx tools read a run folder in a fixed format, whatever solver
wrote it.

```
<run>/
├── fsi.vtkhdf        # written by io4dolfinx
├── parameters.json   # what fsi.vtkhdf can't hold
└── postprocessing/   # output of the vaspx-* tools
```

`fsi.vtkhdf` holds the mesh, written with `io4dolfinx.write_mesh` on a degree-2 geometry (for P2 output, from
`fenicsx_compat.mesh.reconstruct_mesh`), the cell tags `domains` and facet tags `boundaries`
(`io4dolfinx.write_meshtags`), and at each written step the point data `displacement`, `velocity` and `pressure`
(`io4dolfinx.write_point_data`), all at the geometry nodes. The step times and mesh degree come from this file.

The mesh is the reference configuration, and `displacement` is the total displacement from it, not the increment of
a step. The tools that need the deformed geometry, such as the wall shear stress on the deformed wall, add the
displacement of each step to the reference mesh themselves.

A step counts for a field only if the field was written at it: io4dolfinx records the steps each field was
written at, and the tools neither use nor read a field at a step it lacks (such as the time the mesh was
written at, when that is before the first data).

Every tool takes `--folder <run>`, and also `--input`, `--parameters` and `--output` to give the paths
explicitly. Tools that go through the steps take the window `-st/--start-time`, `-et/--end-time` (both
included) and `--stride`. A run that was restarted, possibly on another number of ranks, may have written several files: give
them all with `--input`, in time order. Where two files overlap in time, the later one takes over from its
first step with data. Times within a thousandth of the time step count as the same, in the time window and where
files overlap, since times accumulated by `t += dt` drift from `n * dt`. Points are matched between files by their
coordinates, since io4dolfinx orders them by the partition of the run that wrote them.

### `parameters.json`

| Key | Meaning |
| --- | --- |
| `rho_f`, `mu_f` | Fluid density [kg/m³] and dynamic viscosity [Pa s] |
| `cell_tags` | `fluid` and `solid`: the cell tag of each domain |
| `facet_tags` | `inlet`, `outlets` (a list), `solid_ends`, `fsi` (the fluid–solid interface, a tag or a list of tags) and `outer_wall` |
| `solid_materials` | One entry per solid cell tag: `cell_tag`, `model`, density `rho_s` [kg/m³] and the model's parameters |

For example, that of the cylinder test case:

```json
{
    "rho_f": 1025.0,
    "mu_f": 0.0035,
    "cell_tags": {"fluid": 1, "solid": 2},
    "facet_tags": {"inlet": 2, "outlets": [3], "solid_ends": 11, "fsi": 22, "outer_wall": 33},
    "solid_materials": [
        {"cell_tag": 2, "model": "StVenantKirchhoff", "rho_s": 1000.0, "mu_s": 344827.6, "lambda_s": 3103448.3}
    ]
}
```

## Reading a run in Python

`vasp.postprocessing.postprocessing_fenicsx.fsi_output.FSIOutput` reads a run into dolfinx: the mesh and tags of
the first file, and any point data at any step, onto that mesh or a submesh of it. Tools that don't need dolfinx
use `vasp.postprocessing.vtkhdf`, which reads the same files with `h5py` alone.

## Installing and testing

In an environment with dolfinx 0.12 (conda-forge, the `ghcr.io/fenics/dolfinx/dolfinx:v0.12.0` image, or a
source build), install the `fenicsx` extra, building `scifem` against that dolfinx:

```console
python -m pip install --no-build-isolation ".[fenicsx,test]"
```

The tests are in `tests/fenicsx/` and are skipped where dolfinx is missing. Run them serially and in parallel:

```console
python -m pytest -o addopts="" tests/fenicsx
mpirun -n 3 python -m pytest -o addopts="" tests/fenicsx
```

CI runs them in the dolfinx image on Linux (`.github/workflows/test_fenicsx.yml`).
