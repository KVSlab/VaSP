(overview:fenicsx)=

# FEniCSx post-processing (in development)

VaSP is being ported from legacy FEniCS (`dolfin` 2019.1) to FEniCSx (`dolfinx` 0.12). The FEniCSx tools are
named `vaspx-*`, so that they can be installed next to the legacy `vasp-*` tools while the port is in progress.
They need `dolfinx`, `scifem`, `fenicsx_compat` and `io4dolfinx`; the tools that only use `h5py` say so.

## The mesh

The FEniCSx input mesh is one XDMF file, `<mesh>_tagged.xdmf` with its data in `<mesh>_tagged.h5`, in the layout
that dolfinx's `XDMFFile.write_mesh` and `write_meshtags` write: the grid `mesh` and the meshtags `cell_tags`
(fluid and solid domains) and `facet_tags` (boundaries). The tag values are those of the legacy `mesh.h5`, and
facets marked 0 there are left out. Read it with

```python
from mpi4py import MPI
import dolfinx

with dolfinx.io.XDMFFile(MPI.COMM_WORLD, "my_mesh_tagged.xdmf", "r") as xdmf:
    mesh = xdmf.read_mesh(name="mesh")
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
    cell_tags = xdmf.read_meshtags(mesh, name="cell_tags")
    facet_tags = xdmf.read_meshtags(mesh, name="facet_tags")
```

The points and cells are in the order of `mesh.h5`, so `mesh.geometry.input_global_indices` and
`mesh.topology.original_cell_index` are the legacy vertex and cell numbers.

`vasp-generate-mesh` writes this file next to `my_mesh.h5` (see [Pre-processing](preprocess.md)). For a mesh
made before that, convert the legacy `mesh.h5` with

``` console
vaspx-convert-mesh my_mesh.h5                # writes my_mesh_tagged.xdmf and my_mesh_tagged.h5
vaspx-convert-mesh my_mesh.h5 out/mesh.xdmf  # or another name
```

It takes any cell type of legacy dolfin (intervals, triangles, quadrilaterals, tetrahedra, hexahedra), as named in
the file. It needs only `h5py`, so it also runs in the legacy environment. The output is never named `my_mesh.xdmf`,
because its data would then go to `my_mesh.h5`, the input. A mesh without `domains` and `boundaries`, such as
the `*_fluid_only.h5` of `vasp-separate-mesh`, is refused. It runs serially: under `mpirun` with more than one
process it stops, since every process would write the same files.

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
| `solid_materials` | One entry per solid cell tag: `cell_tag`, `model`, density `rho_s` [kg/m³] and the model's parameters (see {ref}`fenicsx:materials`) |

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

## `vaspx-compute-hemo`: wall shear stress and hemodynamic indices

```console
mpirun -n 8 vaspx-compute-hemo --folder <run> [--start-time T0] [--end-time T1] [--stride N] [--no-wss]
```

The wall is the fluid–solid interface: the facets tagged `fsi` in `parameters.json` (a tag or a list of tags).
At each selected step, the wall shear stress is the tangential part of the viscous traction of the velocity,
evaluated on the fluid side of each wall triangle at its midpoint (a DG0 vector field on the wall). It is
interpolated directly onto the wall, with no projection and no linear solve. The pressure is left out, since it
only adds to the normal traction. From Python, the `Stress` class of
`vasp.postprocessing.postprocessing_fenicsx.compute_hemodynamics` evaluates the WSS in any discontinuous vector
space on the wall, such as DG1; the tool uses DG0, which it writes as cell data.

The wall is the deformed one, at the displacement $\mathbf{d}$ of the step. With
$\mathbf{F} = \mathbf{I} + \nabla \mathbf{d}$, the velocity gradient on the deformed wall is
$\nabla \mathbf{u} \, \mathbf{F}^{-1}$, and its normal follows from the reference normal $\mathbf{N}$ by Nanson's
formula, $\mathbf{n} = \mathbf{F}^{-T} \mathbf{N} / |\mathbf{F}^{-T} \mathbf{N}|$. Then
$\boldsymbol{\sigma} = \mu (\mathbf{G} + \mathbf{G}^T)$ with $\mathbf{G} = \nabla \mathbf{u} \, \mathbf{F}^{-1}$,
the traction is $\mathbf{t} = -\boldsymbol{\sigma} \mathbf{n}$, and the WSS is
$\mathbf{t} - (\mathbf{t} \cdot \mathbf{n}) \mathbf{n}$. The tool stops with an error if the run has no
`displacement`, which the run folder must hold. The values are tractions on the deformed wall, but the output is
written on the reference triangles, with the displacement of the wall to warp them by.

The midpoint value is the average over the triangle where the WSS is linear on it, as it is for a P2 velocity on
an undeformed, straight wall (or one moved by an affine displacement). Otherwise, on the deformed wall, $\mathbf{F}^{-1}$ and the normal vary over the triangle, the
WSS is not linear there, and the midpoint value is an approximation of the average. The legacy
`vasp-compute-hemo` used the reference wall: on a deformed wall its WSS is off by the order of the strain.

The indices are the time averages over the selected steps of VaMPy's definitions: TAWSS, OSI, RRT, ECAP and
TWSSG. The averages use the trapezoidal rule, so the steps don't have to be equally spaced. Where the
denominator of OSI, RRT or ECAP is zero, the index is 0. These are deliberate changes from the legacy
`vasp-compute-hemo`, so its values differ slightly: it took the plain mean of the steps, added the WSS of the
first step over the time step to TWSSG, and gave NaN where the WSS is zero.
`tests/fenicsx/test_hemodynamic_indices_regression.py` checks the indices against closed-form values for WSS that
varies linearly between steps, where the trapezoidal rule is exact, and `tests/test_hemodynamic_indices_v11.py` runs
the same cases on the legacy tool, which fails them.

Output, in `<run>/postprocessing/`, as cell data on the wall triangles:

- `wss.vtkhdf`: `WSS` at every selected step, and the run's `displacement` of the wall as point data, to show the
  deformed wall with ParaView's Warp By Vector. With `--no-wss` this file is not written at all, and one left by
  an earlier run is removed, so that it can't be mistaken for the output of this one.
- `hemodynamic_indices.vtkhdf`: `TAWSS`, `OSI`, `RRT`, `ECAP` and `TWSSG`. The file holds a single time step,
  stamped with the time of the last selected step (not the middle or the start of the averaging window).

On the 100k aneurysm mesh (4455 wall triangles, 101 steps), the tool takes about 3.5 s on 1–8 ranks,
start-up included. The legacy chain on the same window took 14 s for refine, separate and create-hdf5, then
145 s for `vasp-compute-hemo` on 8 ranks.

(fenicsx:compute-stress)=

## Stress and strain: `vaspx-compute-stress`

```console
vaspx-compute-stress --folder <run> [--start-time T0] [--end-time T1] [--stride N]
```

computes, at every `N`-th step with `T0 <= t <= T1`, from the displacement $\mathbf{d}$ with
$\mathbf{F} = \mathbf{I} + \nabla \mathbf{d}$, on the solid cells:

| Field | |
| --- | --- |
| `TrueStress` | Cauchy stress $\boldsymbol{\sigma} = J^{-1} \mathbf{F} \mathbf{S} \mathbf{F}^T$, with $\mathbf{S}$ from the material of each solid cell tag |
| `GreenLagrangeStrain` | $\mathbf{E} = (\mathbf{F}^T \mathbf{F} - \mathbf{I}) / 2$ |
| `MaxPrincipalStress`, `MaxPrincipalStrain` | The largest eigenvalue of $\boldsymbol{\sigma}$ and of $\mathbf{E}$ |

and over those steps the time averages `MaxPrincipalStress_avg` and `MaxPrincipalStrain_avg`, with the trapezoidal
rule, so that the steps need not be evenly spaced (one step: its values). The legacy `vasp-compute-stress` took
the plain mean over the steps instead.

Each field is one value per cell (DG0): its value at the cell's midpoint, and the principal values are the
eigenvalues of those. $\nabla \mathbf{d}$ of the P2 displacement is linear in each (straight) cell, but the strain
and stress are not, so the midpoint value approximates the average over the cell. The legacy
`vasp-compute-stress` projected the fields into DG1. The tool can run in parallel with MPI. It is for 3D runs
only (tetrahedra), as are the material models, and refuses a 2D run.

Output, in `--output` (default `<run>/postprocessing/`):

- `stress_strain.vtkhdf`: the four fields at each step, and the cell tag of each cell as cell data `domains`
  (to pick out a material with ParaView's *Threshold*)
- `stress_strain_avg.vtkhdf`: the two time averages, with `domains`, at the time of the last step

Both are written with io4dolfinx on the solid cells of the run's mesh, with the fields as cell data. A step takes
20 values per solid cell, 160 bytes: a run with 26,730 solid cells (of 86,699) writes 4.3 MB per step, against
6.8 MB per step for its input. On that run (101 steps) the tool took 10 s on one rank and 7 s on four or eight;
the legacy `vasp-compute-stress` took 46 s on eight.

(fenicsx:materials)=

### Material models

`vasp.postprocessing.postprocessing_fenicsx.materials` holds the material models of `solid_materials`. With
$\mathbf{C} = \mathbf{F}^T \mathbf{F}$, $J = \det \mathbf{F}$, $I_1 = \operatorname{tr} \mathbf{C}$ and
$I_2 = (I_1^2 - \operatorname{tr}(\mathbf{C}^2)) / 2$:

| `model` | Parameters | |
| --- | --- | --- |
| `StVenantKirchhoff` (or turtleFSI's `StVenantKirchoff`, `StVenantKirchoffEnergy`) | `mu_s`, `lambda_s` | $\mathbf{S} = \lambda_s \operatorname{tr}(\mathbf{E}) \mathbf{I} + 2 \mu_s \mathbf{E}$ |
| `NeoHookean` | `mu_s`, `lambda_s` | $W = \frac{\mu_s}{2} (I_1 - 3 - 2 \ln J) + \frac{\lambda_s}{2} (J - 1)^2$ |
| `MooneyRivlin` | `mu_s`, `lambda_s`, `C01`, `C10`, `C11` | $W = C_{10} (\bar I_1 - 3) + C_{01} (\bar I_2 - 3) + C_{11} (\bar I_1 - 3)(\bar I_2 - 3) + \frac{K}{2} (J - 1)^2$, with $\bar I_1 = J^{-2/3} I_1$, $\bar I_2 = J^{-4/3} I_2$, $K = \lambda_s + \frac{2}{3} \mu_s$ |
| `Gent` | `mu_s`, `Jm` | $W = -\frac{\mu_s}{2} \left(J_m \ln\left(1 - \frac{I_1 - 3}{J_m}\right) + 2 \ln J\right)$ |

For a model given by its strain energy $W$, $\mathbf{S} = \mathbf{F}^{-1} \partial W / \partial \mathbf{F}$. These
are the hyperelastic models of turtleFSI, and its names are accepted: `StVenantKirchoff` is `StVenantKirchhoff`,
and so is `StVenantKirchoffEnergy`, which turtleFSI computes from
$W = \frac{\lambda_s}{2} \operatorname{tr}(\mathbf{E})^2 + \mu_s \operatorname{tr}(\mathbf{E}^2)$, whose
$\partial W / \partial \mathbf{E}$ is the same $\mathbf{S}$. turtleFSI's viscous term is not part of the stress
here, as in the legacy tool.

## Fluid and solid visualization

`vaspx-create-separate-domain-viz` writes the fields of a run on the fluid and solid parts of the mesh, for
ParaView:

```console
vaspx-create-separate-domain-viz --folder <run>
mpirun -n 4 vaspx-create-separate-domain-viz --folder <run> --start-time 0.951 --end-time 1.902 --stride 2
```

It writes `fluid.vtkhdf` and `solid.vtkhdf` in the output folder, each with the submesh of its domain (degree 2,
as in `fsi.vtkhdf`) and the selected fields at the selected steps. The values are those of `fsi.vtkhdf` at the
same nodes, copied, not interpolated. The solid is the cells of every solid tag of `parameters.json`; when there
are several (one per material), the file also holds them as the cell tags `domains`. If no cell has the tags of
a domain, as after a typo in `parameters.json`, the tool stops before writing anything.

| Option | Default | Meaning |
| --- | --- | --- |
| `--fluid-fields` | `velocity pressure` | fields on the fluid; none to skip `fluid.vtkhdf` |
| `--solid-fields` | `displacement` | fields on the solid; none to skip `solid.vtkhdf` |
| `-st`, `--start-time`, `-et`, `--end-time` | first and last step | time window, ends included |
| `--stride` | 1 | write every `stride`-th step of the window |

The fields are `displacement`, `velocity` and `pressure`. To see the deformed wall, apply ParaView's *Warp By
Vector* to `displacement`; add `displacement` (the mesh motion) to `--fluid-fields` to do the same for the fluid.

On the 100k aneurysm mesh (86,699 cells, 120,123 nodes, 101 steps) it took 4.6 s on one rank and 3.2 s on
four, and wrote 390 MB.

## Spectra and spectrograms

`vaspx-create-spectrum` and `vaspx-create-spectrograms-chromagrams` are the legacy spectral tools on a run's
VTKHDF output. They only use `h5py`, so they run without dolfinx, and serially.

```console
vaspx-create-spectrograms-chromagrams --folder <run> -q v --fsi-region 0.024 0.02 0.03 0.008
vaspx-create-spectrum --folder <run> -q d --fsi-region 0.024 0.02 0.03 0.008 --start-time 0.951 --end-time 1.902
```

They sample a quantity at points of a region: `d` (`displacement`) at solid nodes, `v` (`velocity`) and `p`
(`pressure`) at fluid nodes, the fluid–solid interface with `--interface-only`, or `wss`, the `WSS` that
`vaspx-compute-hemo` wrote to `<output>/wss.vtkhdf` (or `--wss-input`), at wall triangle midpoints. Fluid and solid
are the cells of the `domains` cell tags with the tags of `parameters.json`, or of `--fluid-sampling-domain-id`
and `--solid-sampling-domain-id`.

The samples are chosen before any data is read, from the first file, and stored as coordinates in
`<output>/spectral_samples_<fluid|solid|interface|wall>.npz` (or `--samples`). Later runs with the same sampling
options reuse them, so the spectrum and the spectrograms describe the same points, whatever the input files;
other options choose new ones. Each tool matches the coordinates to the points of each file it reads and reads
only those rows of each step, so it needs no cache. The selected steps must be equally spaced. Output goes to
`<output>/spectrograms/`, with the file names of the legacy tools.

| Option | Default | Meaning |
| --- | --- | --- |
| `-q`, `--quantity` | `v` | `d`, `v`, `p` or `wss` |
| `--component` | `all` | `x`, `y`, `z`, `mag` or `all` (x, y and z together); `p` has `mag` only, also with `all`, and `wss` is its magnitude with `all`, as in the legacy tool (the default color range is for the magnitude) |
| `-st`, `--start-time`, `-et`, `--end-time`, `--stride` | every step | time window, ends included |
| `--sampling-region` | `sphere` | `sphere` or `box` (both need `--fsi-region`), or `domain` (the sampling domain ids); `RandomPoint` only |
| `--fsi-region` | | sphere: `x y z r`; box: `x_min x_max y_min y_max z_min z_max` |
| `--sampling-method` | `RandomPoint` | `RandomPoint`, or `PointList`: the node of the domain (fluid, solid or interface; the wall triangle midpoint for `wss`) nearest each of `--points x y z ...`, whatever the sampling region; each point is logged with the distance it moved, with a warning if that is more than twice the spacing of the nodes there |
| `--n-samples`, `--seed` | 1000, 0 | number of random points (without replacement) and the seed that draws them; a seed draws the same points of a mesh whatever number of ranks wrote it |
| `--lowcut`, `--ylim`, `--overlap-frac`, `--window`, `--num-windows-per-sec`, `--min-color`, `--max-color` | | as for the legacy tools |

On the 200k aneurysm run (240,705 nodes, 101 steps, 1.4 GB), with the file not in the page cache, a velocity
spectrogram took 2.5 s (0.6 s of it reading the samples) and 0.24 GB of memory. The legacy tool on the same data
took 31 s and 1.0 GB, and cached 0.7 GB, before the fixes of KVSlab/VaSP#252, and 3.9 s, 0.29 GB and 0.1 GB after.

## Band-filtered fields: `vaspx-create-hi-pass-viz`

`vaspx-create-hi-pass-viz` filters a field in time at every node and writes the result for ParaView, to show
where in the geometry the content of a frequency band is: the vibration of the wall above the frequencies of the
cardiac cycle, or a single vibration mode.

```console
vaspx-create-hi-pass-viz --folder <run> -q d --bands 25 inf --amplitude
mpirun -n 4 vaspx-create-hi-pass-viz --folder <run> -q d --start-time 0.951 --end-time 1.902 --bands 70 90 150 170
vaspx-create-hi-pass-viz --folder <run> -q strain --bands 25 inf --amplitude
```

Each band is a Butterworth filter of `--order`, designed as second-order sections and applied forward and
backward (`scipy.signal.sosfiltfilt`), so it shifts nothing in time. A band from 0 is a low-pass filter, and one
up to `inf` (or the Nyquist frequency) a high-pass filter. Each band gets its own file,
`<output>/hi_pass/<field>_<low>_to_<high>.vtkhdf`; with `--multiband` all bands are chained into one filter and
one file, so that `--bands 25 inf 140 160 --band-types pass stop --multiband` keeps everything above 25 Hz but a
mode at 140–160 Hz.

With `--amplitude` the file also holds the moving root-mean-square of the filtered field over `--window` steps
(250 by default, 50 for `strain` and `stress`, as in the legacy tool; it must be fewer than the selected steps,
or the moving RMS would be that of the whole series) (`<field>_amplitude`, per component), and its magnitude (vectors) or largest eigenvalue (tensors, as in
Yamamoto et al. 2025): `<field>_amplitude_magnitude`, `MaxPrincipalStrain_amplitude` or
`MaxPrincipalStress_amplitude`. The percentiles of that over the nodes at each step go to
`<field>_<band>_amplitude.csv`, in the columns of the legacy tool: the time; the 95th, 5th, 100th, 0th, 50th,
90th, 10th, 97.5th, 2.5th, 99th and 1st percentiles; and the node of largest amplitude, as its row in the run's
first file (for `strain` and `stress`, the cell's row in the stress tool's output). Three columns follow that the
legacy tool did not write: the position of that node (cell midpoint). Bruneau et al. plot the 99th percentile,
column 10, as the legacy composite spectrogram does.

With `--points x y z [x y z ...]`, the tool also writes the time series at the node of the domain nearest each
point. `<field>_points.csv` lists the points, the nodes found and their distance. For each band,
`<field>_<band>_point_<i>.csv` holds the time, the raw field, the filtered field and, with `--amplitude`, the
amplitude, with the magnitude of each vector. Side by side, the raw and filtered series show what the filter took
away.

`d`, `v` and `p` are read from the run, on the solid (`d`) or the fluid (`v`, `p`) unless `--domain` says
otherwise. `strain` and `stress` are the `GreenLagrangeStrain` and `TrueStress` that `vaspx-compute-stress` wrote
(`<output>/stress_strain.vtkhdf`, or `--stress-strain`), one value per cell: for them, read "cell" for "node"
here, and the output is cell data. Restarted runs read as one series, but the selected steps
must be equally spaced.

| Option | Default | Meaning |
| --- | --- | --- |
| `-q`, `--quantity` | `v` | `d`, `v`, `p`, `strain` or `stress` |
| `--bands` | `25 1000` | pairs of low and high frequencies in Hz |
| `--band-types` | all `pass` | `pass` or `stop`, one per band |
| `--multiband` | off | chain the bands into one filter and one file |
| `--order` | 5 | order of each Butterworth filter |
| `--amplitude`, `--window` | off, 250 (50 for `strain`, `stress`) | write the moving RMS amplitude over `window` steps, which must be fewer than the selected steps |
| `--domain` | `solid` for `d`, `fluid` for `v`, `p` | `fluid`, `solid` or `all`; refused for `strain` and `stress` |
| `--points` | none | x y z of each point to write the time series at, to CSV |
| `-st`, `--start-time`, `-et`, `--end-time`, `--stride` | every step | time window, ends included |

The filter needs the whole time series of a node, so each rank holds its share of the nodes at every selected
step in memory: 8 bytes per component, node and step. A cardiac cycle of 950 steps of velocity on a mesh of 1M
nodes needs about 23 GB in all, 1.4 GB per rank on 16 ranks, and about twice that with `--amplitude`. The first
and last steps carry the filter's start-up transient, and their RMS window is cut short at the ends of the
series, so select a window with some margin.

Differences from `vasp-create-hi-pass-viz`:

- The legacy tool designed its filters as transfer functions (b, a). For an order-5 band-pass with a 25 Hz low
  cut, that form is unstable at a sampling frequency of 20 kHz (2% error at the band) and loses accuracy at 10 kHz.
- It used a sampling frequency of `1/dt - 1` Hz, moving every band edge by `dt` relative.
- Its moving RMS was zero over the first and last half window.
- It wrote the field on the whole mesh.
- It took its point traces at `--point-ids`, node numbers of the separate-domain mesh, and wrote only the raw
  field there, with a plot. `--points` takes coordinates, since dolfinx renumbers the nodes, and adds the filtered
  field and the amplitude; it makes no plot.

On the 100k aneurysm mesh (101 steps at 1 kHz), with `--amplitude --window 50`, displacement (44,740 nodes) took 3.6 s on one
rank and 2.6 s on four, velocity (84,331 nodes) 5.5 s and 3.4 s, and strain (26,730 cells) 5.5 s and 3.4 s; most of
it is writing. The legacy tool's per-node loops alone would take about 80 s, 150 s and 120 s on the same data.

## What replaces the legacy mesh and HDF5 steps

The legacy chain had to run `vasp-refine-mesh`, `vasp-separate-mesh` and `vasp-create-hdf5` before any FEniCS
post-processing. The FEniCSx tools need none of them, so they have no `vaspx-*` versions:

| Legacy step | What it was for | In FEniCSx |
| --- | --- | --- |
| `vasp-refine-mesh` → `Mesh/mesh_refined.h5` | turtleFSI wrote P2 fields as P1 on a refined mesh (`save_deg = 2`), and the tools needed that mesh, numbered as the output | `fsi.vtkhdf` holds the degree-2 mesh, with the P2 values at its nodes |
| `vasp-separate-mesh` → `mesh[_refined]_{fluid,solid}.h5` | fluid and solid meshes for dolfin | `dolfinx.mesh.create_submesh` from the cell tags, in memory, in under a second |
| `vasp-create-hdf5` → `Visualization_separate_domain/{u,d_solid,d}.h5` | a copy of each field on its domain, in dolfin's HDF5 format | `FSIOutput.read` reads any step straight onto a submesh, through its node map |
| `vasp-create-separate-domain-viz` | XDMF files for ParaView | `vaspx-create-separate-domain-viz` |

The tools that read the legacy outputs (`vasp-compute-hemo`, `vasp-compute-stress`, and the h5py tools, which
take node coordinates and domains from the refined mesh) read `fsi.vtkhdf` instead: the dolfinx tools through
`FSIOutput`, the h5py tools through `vasp.postprocessing.vtkhdf`, which gives the points, the cells and the
`domains` cell data.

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
