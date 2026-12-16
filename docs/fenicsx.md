(overview:fenicsx)=

# FEniCSx post-processing (in development)

VaSP is being ported from legacy FEniCS (`dolfin` 2019.1) to FEniCSx (`dolfinx` 0.12). The FEniCSx tools are
named `vaspx-*`, so that they can be installed next to the legacy `vasp-*` tools while the port is in progress.
They need `dolfinx`, `scifem`, `fenicsx_compat` and `io4dolfinx`; the tools that only use `h5py` say so.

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
