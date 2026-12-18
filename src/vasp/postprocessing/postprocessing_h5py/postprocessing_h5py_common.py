# Copyright (c) 2023 David Bruneau
# SPDX-License-Identifier: GPL-3.0-or-later
# Contributions:
#   2023 Daniel Macdonald

"""
This file contains helper functions for creating visualizations outside of FEniCS.
"""

import os
import logging
from pathlib import Path
from typing import Tuple, Union, List, Optional, Sequence
import pickle

import h5py
import pandas as pd
import numpy as np
from numpy import linalg as LA
from tqdm import tqdm
from scipy import signal
import matplotlib.pyplot as plt

from vasp.postprocessing.postprocessing_common import get_domain_ids, output_file_lists


# The file create_transformed_matrix reads each quantity from
MATRIX_XDMF_FILES = {
    'd': 'displacement.xdmf',
    'v': 'velocity.xdmf',
    'p': 'pressure.xdmf',
    'wss': 'WSS.xdmf',
    'mps': 'MaxPrincipalStrain.xdmf',
    'strain': 'GreenLagrangeStrain.xdmf',
    'stress': 'TrueStress.xdmf'
}


def get_coords(mesh_path: Union[str, Path]) -> np.ndarray:
    """
    Get coordinates from a mesh file.

    Args:
        mesh_path (str or Path): Path to the mesh file.

    Returns:
        np.ndarray: Array containing the coordinates.
    """
    with h5py.File(mesh_path, "r") as mesh:
        coords = mesh['mesh/coordinates'][:, :]
    return coords


def get_wss_coords(folder: Union[str, Path]) -> np.ndarray:
    """The wall vertex coordinates of the WSS that vasp-compute-hemo writes to ``folder``/WSS.xdmf."""
    folder = Path(folder)
    h5_files, _, indices = output_file_lists(folder / "WSS.xdmf")
    with h5py.File(folder / h5_files[0], "r") as f:
        return f[f"WSS/WSS_{indices[0]}/mesh/geometry"][:]


def read_wss_wall(group: h5py.Group) -> Tuple[np.ndarray, np.ndarray]:
    """
    The dof map of a step of vasp-compute-hemo's WSS, a DG1 vector function on the fluid mesh's boundary.

    Args:
        group (h5py.Group): The step's group, e.g. ``WSS/WSS_0``.

    Returns:
        Tuple[np.ndarray, np.ndarray]: The dofs of each cell node, shape (cells, nodes, 3), and the wall vertex of
            each cell node, shape (cells, nodes).
    """
    # Stored unsigned: as int64, since numpy 1 makes uint64 + int64 a float
    topology, cells, x_cell_dofs, cell_dofs = (group[name][:].astype(np.int64)
                                               for name in ["mesh/topology", "cells", "x_cell_dofs", "cell_dofs"])
    cells, x_cell_dofs, cell_dofs = cells[:, 0], x_cell_dofs[:, 0], cell_dofs[:, 0]
    nodes = topology.shape[1]
    if np.any(np.diff(x_cell_dofs) != 3 * nodes):
        raise ValueError(f"{group.name} is not a DG1 vector function on a {nodes}-node cell")
    # A cell's dofs are listed component by component
    cell_dofs = cell_dofs[x_cell_dofs[:-1, None] + np.arange(3 * nodes)]
    return cell_dofs.reshape(len(cells), 3, nodes).transpose(0, 2, 1), topology[cells]


def dg1_node_dofs(dof_info: dict, num_components: int) -> np.ndarray:
    """
    The dofs of each node of a DG1 function written with ``write_checkpoint``, from the ``cells``, ``x_cell_dofs``
    and ``cell_dofs`` of its step group (as in the ``dof_info`` of :py:func:`create_transformed_matrix`).

    The rows are the cell nodes, cell by cell in the order of the global cell index, so the rows of two DG1 functions
    on one mesh (e.g. vasp-compute-stress's tensors and MaxPrincipalStrain) are the same nodes. Each row holds the
    dof of every component (row-major for a tensor). Unlike a reshape of the vector into rows of ``num_components``,
    this holds whatever order dolfin numbered the dofs in: vasp-compute-stress writes with
    ``reorder_dofs_serial = False``, which groups a cell's dofs by component instead of by node.

    Args:
        dof_info (dict): ``cells``, ``x_cell_dofs`` and ``cell_dofs`` of the step group.
        num_components (int): The value size: 9 for a 3D tensor, 1 for a scalar.

    Returns:
        np.ndarray: The dofs, shape (cell nodes, num_components).
    """
    cells, x_cell_dofs, cell_dofs = (np.asarray(dof_info[name]).astype(np.int64).ravel()
                                     for name in ["cells", "x_cell_dofs", "cell_dofs"])
    dofs_per_cell = np.diff(x_cell_dofs)
    if len(dofs_per_cell) != len(cells) or np.any(dofs_per_cell != dofs_per_cell[0]) \
            or dofs_per_cell[0] % num_components:
        raise ValueError(f"Not a DG function with {num_components} components on cells of one type")
    nodes = dofs_per_cell[0] // num_components
    order = np.argsort(cells, kind="stable")
    # A cell's dofs are listed component by component
    dofs = cell_dofs[x_cell_dofs[:-1][order, None] + np.arange(dofs_per_cell[0])]
    return dofs.reshape(len(cells), num_components, nodes).transpose(0, 2, 1).reshape(-1, num_components)


def wss_vertex_magnitude(vector: np.ndarray, dofs: np.ndarray, vertices: np.ndarray, num_vertices: int) -> np.ndarray:
    """The magnitude of the WSS at each wall vertex: the mean of the DG1 magnitudes of the vertex's cells there."""
    magnitude = LA.norm(vector[dofs], axis=-1)
    total = np.bincount(vertices.ravel(), magnitude.ravel(), minlength=num_vertices)
    return total / np.bincount(vertices.ravel(), minlength=num_vertices)


def get_domain_ids_specified_region(mesh_path: Union[str, Path], fluid_sampling_domain_id: int,
                                    solid_sampling_domain_id: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Obtain node IDs for the fluid, solid, and all elements within specified regions of the input mesh.

    Args:
        mesh_path (str or Path): The file path of the input mesh.
        fluid_sampling_domain_id (int): Domain ID for the fluid region to be sampled.
        solid_sampling_domain_id (int): Domain ID for the solid region to be sampled.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: Node IDs for fluid, solid, and all elements.
    """
    with h5py.File(mesh_path, "r") as vector_data:
        domains_loc = 'domains/values'
        domains = vector_data[domains_loc][:]  # Open domain array
        id_solid = np.nonzero(domains == solid_sampling_domain_id)  # domain = 2 is the solid
        id_fluid = np.nonzero(domains == fluid_sampling_domain_id)  # domain = 1 is the fluid

        topology_loc = 'domains/topology'
        all_topology = vector_data[topology_loc][:, :]
        solid_topology = all_topology[id_solid, :]
        fluid_topology = all_topology[id_fluid, :]

        solid_ids = np.unique(solid_topology)  # Unique node ID's in the solid topology, sorted in ascending order
        fluid_ids = np.unique(fluid_topology)  # Unique node ID's in the fluid topology, sorted in ascending order
        all_ids = np.unique(all_topology)

    return fluid_ids, solid_ids, all_ids


def get_interface_ids(mesh_path: Union[str, Path], fluid_domain_id: Union[int, list[int]],
                      solid_domain_id: Union[int, list[int]]) -> np.ndarray:
    """
    Get the interface node ID's between fluid and solid domains from the given mesh file.

    Args:
        mesh_path (str or Path): Path to the mesh file.
        fluid_domain_id (int or list): ID of the fluid domain
        solid_domain_id (int or list): ID of the solid domain

    Returns:
        np.ndarray: Array containing the interface node IDs.
    """
    fluid_ids, solid_ids, _ = get_domain_ids(Path(mesh_path), fluid_domain_id, solid_domain_id)

    # Find the intersection of fluid and solid node ID's
    interface_ids_set = set(fluid_ids) & set(solid_ids)

    # Convert the set to a NumPy array
    interface_ids = np.array(list(interface_ids_set))

    return interface_ids


def get_sampling_constants(df: pd.DataFrame, start_t: float, end_t: float) -> Tuple[float, int, float]:
    """
    Calculate sampling constants from a DataFrame.

    Args:
        df (DataFrame): The input DataFrame, one column per sample. If its column labels are the sample times, as
            :py:func:`read_npz_rows` gives them, the sample rate is the inverse of their spacing; otherwise the
            samples are taken to span ``end_t - start_t``.
        start_t (float): The start time of the data.
        end_t (float): The end time of the data.

    Returns:
        Tuple[float, int, float]: A tuple containing the period (T), number of samples per cycle (nsamples),
        and sample rate (fs).

    Author:
        Daniel Macdonald
    """
    T = end_t - start_t
    nsamples = df.shape[1]
    if nsamples > 1 and pd.api.types.is_float_dtype(df.columns):
        times = df.columns.to_numpy()
        fs = (nsamples - 1) / (times[-1] - times[0])
    else:
        fs = nsamples / T
    return T, nsamples, fs


def select_steps(times: Sequence[float], start_t: float, end_t: float, stride: int = 1) -> List[int]:
    """
    The saved steps that :py:func:`create_transformed_matrix` makes a column of.

    Args:
        times (Sequence[float]): The time of each saved step, in order.
        start_t (float): Start of the time window.
        end_t (float): End of the time window.
        stride (int): Take every ``stride``-th step of the window, from its first.

    Returns:
        List[int]: The indices in ``times`` of every ``stride``-th step with ``start_t <= time <= end_t``.
    """
    # Saved times carry rounding errors: a step on either end of the window belongs to it
    tol = 1e-6 * float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    in_window = [i for i, t in enumerate(times) if start_t - tol <= t <= end_t + tol]
    return in_window[::stride]


def read_npz_files(filepath: Union[str, Path]) -> pd.DataFrame:
    """
    Read data from an npz file and return it as a DataFrame.

    Args:
        filepath (str or Path): Path to the npz file.

    Returns:
        pd.DataFrame: DataFrame containing the data.
    """
    logging.info(f'--- Reading data from: {filepath}')
    data = np.load(filepath)['component']
    df = pd.DataFrame(data, copy=False)
    df.index.names = ['Ids']
    logging.info('--- DataFrame creation complete.')
    return df


def matrix_times(input_path: Union[str, Path], quantity: str, start_t: float, end_t: float,
                 stride: int = 1) -> np.ndarray:
    """The times of the columns of the matrix that :py:func:`create_transformed_matrix` makes with these arguments."""
    _, time_ts, _ = output_file_lists(Path(input_path) / MATRIX_XDMF_FILES[quantity])
    return np.asarray(time_ts)[select_steps(time_ts, start_t, end_t, stride)]


# The row layout of the stress and strain matrices: the cell nodes of dg1_node_dofs. Caches without it took the rows
# from a reshape of the vector, which mixed the tensor's components
TENSOR_LAYOUT = "dg1_cell_nodes"


def cache_matches(filepath: Union[str, Path], times: np.ndarray, ids: Optional[np.ndarray] = None,
                  layout: Optional[str] = None) -> bool:
    """
    Whether the npz file ``filepath`` exists and holds a matrix of :py:func:`create_transformed_matrix` that can be
    used as it is.

    Args:
        filepath (str or Path): Path to the npz file.
        times (np.ndarray): The times its columns must have, from :py:func:`matrix_times`.
        ids (np.ndarray, optional): The nodes its rows must belong to, sorted; not checked if None.
        layout (str, optional): The row layout it must have been made with (TENSOR_LAYOUT for stress and strain);
            not checked if None.

    Returns:
        bool: False if the file is missing, has no ``times`` (made before they were stored, with other steps),
            has other times or rows, or ends in a column of zeros, which older releases left after the last step or
            cached after an error.
    """
    if not Path(filepath).exists():
        return False
    with np.load(filepath) as data:
        if "times" not in data.files or data["times"].shape != np.shape(times) \
                or not np.allclose(data["times"], times, rtol=1e-12, atol=0):
            return False
        if ids is not None and ("ids" not in data.files or not np.array_equal(data["ids"], ids)):
            return False
        if layout is not None and ("layout" not in data.files or str(data["layout"]) != layout):
            return False
        component = data["component"]
        return component.shape[1] == len(times) and bool(np.any(component[:, -1] != 0))


def read_npz_rows(filepath: Union[str, Path], node_ids: np.ndarray) -> pd.DataFrame:
    """
    Read the rows of the nodes ``node_ids`` from an npz file written by :py:func:`create_transformed_matrix`.

    Args:
        filepath (str or Path): Path to the npz file.
        node_ids (np.ndarray): Node IDs to read, which the file's ``ids`` must contain.

    Returns:
        pd.DataFrame: One row per node, indexed by node ID, with the time of each column as its label.
    """
    logging.info(f'--- Reading data from: {filepath}')
    with np.load(filepath) as data:
        ids = data["ids"]
        rows = np.searchsorted(ids, node_ids)
        if np.any(rows >= len(ids)) or np.any(ids[np.minimum(rows, len(ids) - 1)] != node_ids):
            raise ValueError(f"{filepath} lacks some of the requested nodes")
        columns = pd.Index(data["times"], name="Time") if "times" in data.files else None
        df = pd.DataFrame(data["component"][rows], index=pd.Index(node_ids, name="Ids"), columns=columns)
    return df


def create_transformed_matrix(input_path: Union[str, Path], output_folder: Union[str, Path],
                              mesh_path: Union[str, Path], case_name: str, start_t: float, end_t: float, quantity: str,
                              fluid_domain_id: Union[int, list[int]], solid_domain_id: Union[int, list[int]],
                              stride: int = 1, ids: Optional[np.ndarray] = None
                              ) -> Tuple[float, Optional[dict[str, np.ndarray]], Optional[dict[str, np.ndarray]]]:
    """
    Create a transformed matrix from simulation data.

    Args:
        input_path (str or Path): Path to the input simulation data; for wss, the Hemodynamic_indices folder of
            vasp-compute-hemo.
        output_folder (str or Path): Path to the output folder where the transformed matrix will be stored.
        mesh_path (str or Path): Path to the input mesh data.
        case_name (str): Name of the simulation case.
        start_t (float): Start time for extracting data.
        end_t (float): End time for extracting data. The matrix has a column for every ``stride``-th saved step
            with a time in [start_t, end_t], from the first (see :py:func:`select_steps`), and each file stores the
            times of the columns as ``times``.
        quantity (str): Quantity to extract (e.g., 'd' for displacement, 'v' for velocity).
        fluid_domain_id (int or list): ID of the fluid domain
        solid_domain_id (int or list): ID of the solid domain
        stride (int): Stride for selecting timesteps.
        ids (np.ndarray, optional): Node IDs to make the matrix for, e.g. a sampling region; sorted and deduplicated
            first. Row i of each file's ``component`` belongs to node ``ids[i]``, stored as ``ids``. By default:
            every node of the mesh at ``mesh_path`` for d, v and p, every wall vertex for wss, and every row of the
            data for mps (the DG1 dofs of MaxPrincipalStrain, as vasp-compute-stress writes it). The wss matrix
            holds the magnitude of the WSS at each wall vertex of WSS.h5.
            Not supported for stress and strain, whose rows are the DG1 nodes of a tensor (one per cell corner, in
            dof order); their files have no ``ids``.

    Returns:
        Tuple[float, Optional[dict[str, np.ndarray]], Optional[dict[str, np.ndarray]]]:
            The time between files, and the dof information of the quantity and of its amplitude
            (MaxPrincipalStrain), both None unless the quantity is stress or strain.
    """
    logging.info(f"--- Creating matrix for case {case_name}...")
    input_path = Path(input_path)
    output_folder = Path(output_folder)

    # Create output directory if it doesn't exist
    if not output_folder.exists():
        output_folder.mkdir(parents=True)
        logging.info(f'--- Output directory created: {output_folder}')
    else:
        logging.info(f'--- Output directory already exists: {output_folder}')

    # Get node ID's from input mesh. If save_deg=2, you can supply the original mesh to get the data for the
    # corner nodes, or supply a refined mesh to get the data for all nodes (very computationally intensive)
    if ids is not None and quantity in {"stress", "strain"}:
        raise ValueError("A matrix for some nodes only is not supported for stress and strain")
    if ids is not None:
        ids = np.unique(ids)  # read_npz_rows and cache_matches rely on sorted ids
    if ids is None and quantity in {"d", "v", "p"}:
        _, _, ids = get_domain_ids(Path(mesh_path), fluid_domain_id, solid_domain_id)

    # Get name of xdmf file
    xdmf_files = MATRIX_XDMF_FILES

    if quantity in xdmf_files:
        xdmf_path = input_path / xdmf_files[quantity]
    else:
        raise ValueError("Invalid value for quantity. Please use 'd', 'v', 'p', 'wss', 'stress', or 'strain'.")

    # Get information about h5 files associated with xdmf file and also information about the timesteps
    logging.info("--- Getting information about h5 files...")
    h5_ts, time_ts, index_ts = output_file_lists(xdmf_path)

    # Calculate the time between files from the xdmf file
    time_between_files = time_ts[2] - time_ts[1]

    # Open up the first h5 file to get the number of timesteps and nodes for the output data
    first_h5_file = input_path / h5_ts[0]
    vector_data = h5py.File(first_h5_file, 'r')

    # Define a dictionary with format strings for array names
    quantity_to_array = {
        "wss": "WSS/WSS_{}/vector",
        "mps": "MaxPrincipalStrain/MaxPrincipalStrain_{}/vector",
        "stress": "TrueStress/TrueStress_{}/vector",
        "strain": "GreenLagrangeStrain/GreenLagrangeStrain_{}/vector",
    }

    # In case of wss, mps, strain, we need to get the more information from h5 file
    name_of_quantity_in_h5 = list(vector_data.keys())[0]
    first_data = name_of_quantity_in_h5 + "/" + name_of_quantity_in_h5 + "_0"
    dof_info_name = [
        "cell_dofs",
        "cells",
        "mesh/geometry",
        "mesh/topology",
        "x_cell_dofs",
    ]
    dof_info = [first_data + "/" + name for name in dof_info_name]

    # get information about dofs
    if quantity in {"stress", "strain"}:
        dof_info_dict = {name: np.array(vector_data[key][:]) for name, key in zip(dof_info_name, dof_info)}
    else:
        dof_info_dict = None

    if quantity in {"stress", "strain"}:
        xdmf_path_amplitude = input_path / xdmf_files["mps"]
        h5_ts_amplitude, _, _ = output_file_lists(xdmf_path_amplitude)
        first_h5_file_amplitude = input_path / h5_ts_amplitude[0]
        vector_data_amplitude = h5py.File(first_h5_file_amplitude, 'r')
        name_of_quantity_in_h5_amplitude = list(vector_data_amplitude.keys())[0]
        first_data_amplitude = name_of_quantity_in_h5_amplitude + "/" + name_of_quantity_in_h5_amplitude + "_0"
        dof_info_amplitude = [first_data_amplitude + "/" + name for name in dof_info_name]
        dof_info_dict_amplitude = {name: np.array(vector_data_amplitude[key][:])
                                   for name, key in zip(dof_info_name, dof_info_amplitude)}
        vector_data_amplitude.close()
    else:
        dof_info_dict_amplitude = None

    # Get the format string from the dictionary based on the quantity
    format_string = quantity_to_array.get(quantity, 'VisualisationVector/{}')
    array_name = format_string.format(0)

    if quantity == "wss":
        wss_dofs, wss_vertices = read_wss_wall(vector_data[first_data])
        num_wall_vertices = len(vector_data[first_data]["mesh/geometry"])
        if ids is None:
            ids = np.arange(num_wall_vertices)
    if ids is None:
        ids = np.arange(vector_data[array_name].shape[0])

    vector_array = vector_data[array_name][:, :]
    if quantity in {"stress", "strain"}:
        assert dof_info_dict is not None
        # The dofs of the 9 components of each cell node
        tensor_dofs = dg1_node_dofs(dof_info_dict, 9)

    # For wss/mps/strain, there is no need to get the ids from the mesh file
    # vector_array = vector_array_all[ids, :]
    num_ts = int(len(time_ts))  # Total amount of timesteps in original file

    logging.info(f"--- Total number of timesteps: {num_ts}")

    # The steps to make a column of, selected by their saved time: the index of a step doesn't follow from dt
    # when not every step was saved, nor for wss, stress and strain, which hold the steps vasp-compute-hemo or
    # vasp-compute-stress processed
    selected_steps = select_steps(time_ts, start_t, end_t, stride)
    if not selected_steps:
        raise ValueError(f"No timesteps of {xdmf_path} between {start_t} and {end_t}")

    # Get shape of output data
    num_rows = len(tensor_dofs) if quantity in {"stress", "strain"} else len(ids)
    num_cols = len(selected_steps)

    # Pre-allocate the arrays for the formatted data
    if quantity in {"v", "d"}:
        quantity_x, quantity_y, quantity_z = [np.zeros((num_rows, num_cols)) for _ in range(3)]
    elif quantity in {"stress", "strain"}:
        quantity_11, quantity_12, quantity_22, quantity_23, quantity_33, quantity_31 = \
            [np.zeros((num_rows, num_cols)) for _ in range(6)]

    quantity_magnitude = np.zeros((num_rows, num_cols))

    # Initialize variables
    tol = 1e-8  # temporal spacing tolerance
    h5_file_prev = None

    for idx_zeroed, i in enumerate(tqdm(selected_steps, desc="--- Transferring timestep", unit="step")):
        time_file = time_ts[i]

        # Check if the spacing between files is not equal to the intended timestep
        if i > 0 and np.abs(time_file - time_ts[i - 1] - time_between_files) > tol:
            logging.warning('WARNING: Uneven temporal spacing detected!!')

        # Open input h5 file
        h5_file = input_path / h5_ts[i]

        if h5_file != h5_file_prev:
            vector_data.close()
            vector_data = h5py.File(h5_file, 'r')

        h5_file_prev = h5_file

        # Open Vector Array from h5 file
        array_name = format_string.format(index_ts[i])
        vector_array_full = vector_data[array_name][:, :]

        # Get required data depending on whether pressure, displacement, or velocity
        if quantity == "wss":
            quantity_magnitude[:, idx_zeroed] = wss_vertex_magnitude(vector_array_full[:, 0], wss_dofs, wss_vertices,
                                                                     num_wall_vertices)[ids]
        elif quantity in {"p", "mps"}:
            quantity_magnitude[:, idx_zeroed] = vector_array_full[ids, 0]
        elif quantity in {"stress", "strain"}:
            # The tensor at each cell node, row-major
            vector_array = vector_array_full[:, 0][tensor_dofs]
            quantity_11[:, idx_zeroed] = vector_array[:, 0]
            quantity_12[:, idx_zeroed] = vector_array[:, 1]
            quantity_22[:, idx_zeroed] = vector_array[:, 4]
            quantity_23[:, idx_zeroed] = vector_array[:, 5]
            quantity_33[:, idx_zeroed] = vector_array[:, 8]
            quantity_31[:, idx_zeroed] = vector_array[:, 6]
        else:
            vector_array = vector_array_full[ids, :]
            quantity_x[:, idx_zeroed] = vector_array[:, 0]
            quantity_y[:, idx_zeroed] = vector_array[:, 1]
            quantity_z[:, idx_zeroed] = vector_array[:, 2]
            quantity_magnitude[:, idx_zeroed] = LA.norm(vector_array, axis=1)

    vector_data.close()
    logging.info("--- Finished reading h5 files")
    # Create output h5 file
    if quantity in {"d", "v"}:
        formatted_data = [quantity_magnitude, quantity_x, quantity_y, quantity_z]
        component_names = ["mag", "x", "y", "z"]
    elif quantity in {"stress", "strain"}:
        formatted_data = [quantity_11, quantity_12, quantity_22, quantity_23, quantity_33, quantity_31]
        component_names = ["11", "12", "22", "23", "33", "31"]
    else:
        component_names = ["mag"]

    for i, component_name in enumerate(tqdm(component_names, desc="--- Writing component files", unit="component")):
        # Create output path
        output_file_name = f"{quantity}_{component_name}.npz"
        output_path = output_folder / output_file_name

        # Remove old file path
        if output_path.exists():
            output_path.unlink()

        # Store output in npz file, with the node of each row and the time of each column
        times = np.asarray(time_ts)[selected_steps]
        if quantity in {"strain", "stress"}:
            np.savez(output_path, component=formatted_data[i], times=times, layout=TENSOR_LAYOUT)
        elif quantity in {"v", "d"}:
            np.savez(output_path, component=formatted_data[i], ids=ids, times=times)
        else:
            np.savez(output_path, component=quantity_magnitude, ids=ids, times=times)

    # save dof_info_dict in case of strain
    if quantity in {"stress", "strain"}:
        with open(output_folder / "dof_info.pkl", "wb") as f:
            pickle.dump(dof_info_dict, f)
        with open(output_folder / "dof_info_amplitude.pkl", "wb") as f:
            pickle.dump(dof_info_dict_amplitude, f)

    logging.info("--- Finished writing component files\n")
    return time_between_files, dof_info_dict, dof_info_dict_amplitude


def create_point_trace(formatted_data_folder: str, output_folder: str, point_ids: List[int],
                       time_between_files: float, start_t: float, dvp: str) -> None:
    """
    Create point traces for specified point IDs and save the results in CSV and PNG files.

    Args:
        formatted_data_folder (str): Path to the folder containing formatted data.
        output_folder (str): Path to the folder where output files will be saved.
        point_ids (List[int]): List of point IDs for which traces will be created.
        time_between_files (float): Time between files in seconds.
        start_t (float): Start time of the simulation.
        dvp (str): Type of visualization ('v' for velocity, 'd' for displacement, 'p' for pressure).

    Returns:
        None
    """

    # Get input data
    components_data = []
    component_names = ["mag", "x", "y", "z"]

    for i, component_name in enumerate(tqdm(component_names, desc="--- Loading data")):
        if dvp == "p" and i > 0:
            break

        file_str = f"{dvp}_{component_name}.npz"
        matching_files = [file for file in os.listdir(formatted_data_folder) if file_str in file]

        if not matching_files:
            raise FileNotFoundError(f"No file found for {file_str}")

        component_file = matching_files[0]
        component_data = np.load(Path(formatted_data_folder) / component_file)['component']
        components_data.append(component_data)

    # Create name for output file, define output path
    if dvp == "v":
        viz_type = 'velocity'
    elif dvp == "d":
        viz_type = 'displacement'
    elif dvp == "p":
        viz_type = 'pressure'
    else:
        raise ValueError("Input 'd', 'v' or 'p' for dvp")

    num_ts = components_data[0].shape[1]
    time_plot = np.arange(start_t, num_ts * time_between_files + start_t, time_between_files)

    # Create output directory
    output_path = Path(output_folder)

    if output_path.exists():
        logging.debug(f"--- Output folder '{output_path}' already exists.")
    else:
        output_path.mkdir(parents=True, exist_ok=True)
        logging.debug(f"--- Output folder '{output_path}' created.")

    print(f"--- Processing point IDs: {point_ids}")
    for point_id in point_ids:
        output_string = f"{viz_type}_point_id_{point_id}"  # Base filename
        num_columns = 2 if dvp == "p" else 5
        output_data = np.zeros((num_ts, num_columns))
        output_data[:, 0] = time_plot

        for i in range(1, num_columns):
            output_data[:, i] = components_data[i - 1][point_id, :]

        point_trace_file = output_path / f"{output_string}.csv"
        point_trace_graph_file = output_path / f"{output_string}.png"

        header = "time (s), Magnitude" if dvp == "p" else "time (s), Magnitude, X Component, Y Component, Z Component"
        np.savetxt(point_trace_file, output_data, delimiter=",", header=header)

        # Plot and Save
        plt.plot(output_data[:, 0], output_data[:, 1], label="Mag")
        if dvp != "p":
            plt.plot(output_data[:, 0], output_data[:, 2], label="X")
            plt.plot(output_data[:, 0], output_data[:, 3], label="Y")
            plt.plot(output_data[:, 0], output_data[:, 4], label="Z")

        plt.title(f'Point # {point_id}')
        if dvp == "p":
            plt.ylabel("Pressure (Pa) Not including 80-120 perfusion pressure")
        elif dvp == "v":
            plt.ylabel("Velocity (m/s)")
        elif dvp == "d":
            plt.ylabel("Displacement (m)")

        plt.xlabel('Simulation Time (s)')
        plt.legend()

        plt.savefig(point_trace_graph_file)
        plt.close()

    print(f"--- Point traces saved at: {output_folder}")


def create_xdmf_file(num_ts: int, time_between_files: float, start_t: float, n_elements: int,
                     n_nodes: int, att_type: str, viz_type: str, output_folder: Path) -> None:
    """
    Create an XDMF file for a time series visualization.

    Args:
        num_ts (int): Number of time steps.
        time_between_files (float): Time interval between files.
        start_t (float): Starting time.
        n_elements (int): Number of elements.
        n_nodes (int): Number of nodes.
        att_type (str): Type of attribute - "Scalar", "Vector", or "Tensor".
        viz_type (str): Visualization type.
        output_folder (Path): Path to the output folder.

    Returns:
        None

    Raises:
        ValueError: If an unsupported attribute type is provided.
    """
    # Create strings
    num_el = str(n_elements)
    num_nodes = str(n_nodes)
    if att_type == "Scalar":
        n_dim = '1'
    elif att_type == "Tensor":
        n_dim = '9'
    elif att_type == "Vector":
        n_dim = '3'
    else:
        raise ValueError("Attribute type must be one of 'Scalar', 'Vector', or 'Tensor'.")

    # Write lines of xdmf file
    lines = f'''<?xml version="1.0"?>
<!DOCTYPE Xdmf SYSTEM "Xdmf.dtd" []>
<Xdmf Version="3.0" xmlns:xi="http://www.w3.org/2001/XInclude">
  <Domain>
    <Grid Name="TimeSeries_{viz_type}" GridType="Collection" CollectionType="Temporal">
      <Grid Name="mesh" GridType="Uniform">
        <Topology NumberOfElements="{num_el}" TopologyType="Tetrahedron" NodesPerElement="4">
          <DataItem Dimensions="{num_el} 4" NumberType="UInt" Format="HDF">{viz_type}.h5:/Mesh/0/mesh/topology</DataItem>
        </Topology>
        <Geometry GeometryType="XYZ">
          <DataItem Dimensions="{num_nodes} 3" Format="HDF">{viz_type}.h5:/Mesh/0/mesh/geometry</DataItem>
        </Geometry>
'''  # noqa

    for idx in range(num_ts):
        time_value = str(idx * time_between_files + start_t)
        lines += f'''\
        <Time Value="{time_value}" />
        <Attribute Name="{viz_type}" AttributeType="{att_type}" Center="Node">
          <DataItem Dimensions="{num_nodes} {n_dim}" Format="HDF">{viz_type}.h5:/VisualisationVector/{idx}</DataItem>
        </Attribute>
      </Grid>
'''

        if idx == num_ts - 1:
            break

        lines += f'''\
      <Grid>
        <xi:include xpointer="xpointer(//Grid[@Name=&quot;TimeSeries_{viz_type}&quot;]/Grid[1]/*[self::Topology or self::Geometry])" />
'''  # noqa

    lines += '''\
    </Grid>
  </Domain>
</Xdmf>
'''

    # Writing lines to file
    xdmf_path = output_folder / f'{viz_type}.xdmf'

    # Remove old file if it exists
    if xdmf_path.exists():
        logging.debug(f'--- Removing existing file at: {xdmf_path}')
        xdmf_path.unlink()

    with open(xdmf_path, 'w') as xdmf_file:
        logging.debug(f'--- Writing XDMF file: {xdmf_path}')
        xdmf_file.write(lines)


def create_checkpoint_xdmf_file(num_ts: int, time_between_files: float, start_t: float, n_cells: int,
                                n_nodes: int, att_type: str, viz_type: str, output_folder: Path) -> None:
    """
    Create an XDMF file for a time series visualization.
    This function is specifically for the data genearted by FEniCS `write_checkpoint` function.

    Args:
        num_ts (int): Number of time steps.
        time_between_files (float): Time interval between files.
        start_t (float): Starting time.
        n_cells (int): Number of cells the function is on: those of its dof map (``cells``), not the mesh's, which
            for save_deg 2 is the refined mesh, with 8 cells for each.
        n_nodes (int): Number of nodes.
        att_type (str): Type of attribute - "Scalar", "Vector", or "Tensor".
        viz_type (str): Visualization type.
        output_folder (Path): Path to the output folder.

    Returns:
        None

    Raises:
        ValueError: If an unsupported attribute type is provided.

    Note
    ----
    We assume that the function is discontinuous Galerkin and the element degree is 1.
    """
    if att_type == "Scalar":
        n_dim = 1
    elif att_type == "Tensor":
        n_dim = 9
    elif att_type == "Vector":
        n_dim = 3
    else:
        raise ValueError("Attribute type must be one of 'Scalar', 'Vector', or 'Tensor'.")

    # Create strings
    num_dof_per_cell = 4
    num_tetrachedra = n_cells
    total_num_dof = num_tetrachedra * num_dof_per_cell * n_dim
    num_x_cell_dof = num_tetrachedra + 1
    total_num_dof_str = str(total_num_dof)
    num_x_cell_dof_str = str(num_x_cell_dof)
    num_tetrachedra_str = str(num_tetrachedra)
    num_nodes_str = str(n_nodes)
    # Write lines of xdmf file
    lines = f'''<?xml version="1.0"?>
<Xdmf Version="3.0">
  <Domain>
    <Grid GridType="Collection" CollectionType="Temporal" Name="{viz_type}">
'''  # noqa

    for idx in range(num_ts):
        time_value = str(idx * time_between_files + start_t)
        lines += f'''\
      <Grid Name="{viz_type}_{idx}" GridType="Uniform">
        <Topology NumberOfElements="{num_tetrachedra_str}" TopologyType="Tetrahedron" NodesPerElement="4">
          <DataItem Dimensions="{num_tetrachedra_str} 4" NumberType="UInt" Format="HDF">{viz_type}.h5:{viz_type}/{viz_type}_0/mesh/topology</DataItem>
        </Topology>
        <Geometry GeometryType="XYZ">
          <DataItem Dimensions="{num_nodes_str} 3" Format="HDF">{viz_type}.h5:{viz_type}/{viz_type}_0/mesh/geometry</DataItem>
        </Geometry>
         <Time Value="{time_value}" />
        <Attribute ItemType="FiniteElementFunction" ElementFamily="DG" ElementDegree="1" ElementCell="tetrahedron" Name="{viz_type}" Center="Other" AttributeType="{att_type}">
          <DataItem Dimensions="{total_num_dof_str} 1" NumberType="UInt" Format="HDF">{viz_type}.h5:{viz_type}/{viz_type}_0/cell_dofs</DataItem>
          <DataItem Dimensions="{total_num_dof_str} 1" NumberType="Float" Format="HDF">{viz_type}.h5:{viz_type}/{viz_type}_{idx}/vector</DataItem>
          <DataItem Dimensions="{num_x_cell_dof_str} 1" NumberType="UInt" Format="HDF">{viz_type}.h5:{viz_type}/{viz_type}_0/x_cell_dofs</DataItem>
          <DataItem Dimensions="{num_tetrachedra_str} 1" NumberType="UInt" Format="HDF">{viz_type}.h5:{viz_type}/{viz_type}_0/cells</DataItem>
        </Attribute>
      </Grid>
'''   # noqa
        if idx == num_ts - 1:
            break
    lines += '''\
    </Grid>
  </Domain>
</Xdmf>
'''

    # Writing lines to file
    xdmf_path = output_folder / f'{viz_type}.xdmf'

    # Remove old file if it exists
    if xdmf_path.exists():
        logging.debug(f'--- Removing existing file at: {xdmf_path}')
        xdmf_path.unlink()

    with open(xdmf_path, 'w') as xdmf_file:
        logging.debug(f'--- Writing XDMF file: {xdmf_path}')
        xdmf_file.write(lines)


def calculate_windowed_rms(signal_array: np.ndarray, window_size: int, window_type: str = "flat") -> np.ndarray:
    """
    Calculate the windowed root mean squared (RMS) amplitude of a signal.

    Args:
        signal_array (numpy.ndarray): Input signal.
        window_size (int): Size of the window in number of timesteps.
        window_type (str, optional): Type of window function to use. Default is "flat".
            Supported window types: "flat", "tukey", "hann", "blackmanharris", "flattop".

    Returns:
        numpy.ndarray: Windowed RMS amplitudes.

    References:
         https://stackoverflow.com/questions/8245687/numpy-root-mean-squared-rms-smoothing-of-a-signal
         https://stackoverflow.com/questions/47484899/moving-average-produces-array-of-different-length
    """
    # Calculate squared amplitudes of the signal
    signal_squared = np.power(signal_array, 2)

    # Define window functions for different types
    window_functions = {
        "flat": np.ones(window_size) / float(window_size),
        "tukey": signal.windows.tukey(window_size) / float(window_size),
        "hann": signal.windows.hann(window_size) / float(window_size),
        "blackmanharris": signal.windows.blackmanharris(window_size) / float(window_size),
        "flattop": signal.windows.flattop(window_size) / float(window_size),
    }

    # Select the appropriate window function based on the specified window type
    window = window_functions.get(window_type, np.ones(window_size) / float(window_size))

    # Calculate the RMS using convolution
    # TODO: consider using scipy.signal.fftconvolve for faster computation
    RMS = np.sqrt(np.convolve(signal_squared, window, mode="valid"))

    len_RMS = len(RMS)
    len_signal_squared = len(signal_squared)
    pad_length = int((len_signal_squared - len_RMS) / 2)

    # Pad the RMS array to match the length of the original signal
    RMS_padded = np.zeros(len_signal_squared)
    for i in range(len_signal_squared):
        if pad_length <= i < len_RMS + pad_length:
            RMS_padded[i] = RMS[i - pad_length]

    return RMS_padded


def get_eig(T: np.ndarray) -> float:
    """
    Analytically calculate eigenvalues for a three-dimensional tensor T with a
    characteristic polynomial equation of the form

                lambda^3 - I1*lambda^2 + I2*lambda - I3 = 0   .

    Since the characteristic polynomial is in its normal form , the eigenvalues
    can be determined using Cardanos formula. This algorithm is based on:
    "Efficient numerical diagonalization of hermitian 3 by 3 matrices" by
    J.Kopp, eqn 21-34, with coefficients: c2=-I1, c1 = I2, c3 = -I3).

    NOTE:
    The method implemented here, implicitly assumes that the polynomial has
    only real roots, since imaginary ones should not occur in this use case.

    In order to ensure eigenvalues with algebraic multiplicity of 1, the idea
    of numerical perturbations is adopted from "Computation of isotropic tensor
    functions" by C. Miehe (1993). Since direct comparisons with conditionals
    have proven to be very slow, not the eigenvalues but the coefficients
    occuring during the calculation of them are perturbated to get distinct
    values.

    Args:
        T (np.ndarray): Three-dimensional tensor.

    Returns:
        float: First eigenvalue.

    References:
        https://fenicsproject.discourse.group/t/hyperelastic-model-problems-on-plotting-stresses/3130/6
    """
    # Determine perturbation from tolerance
    tol1 = 1e-16
    pert1 = 2 * tol1
    tol2 = 1e-24
    pert2 = 2 * tol2
    tol3 = 1e-40
    pert3 = 2 * tol3

    # Get required invariants
    I1 = np.trace(T)
    I2 = 0.5 * (np.trace(T) ** 2 - np.tensordot(T, T))
    I3 = np.linalg.det(T)

    # Determine terms p and q according to the paper
    p = I1 ** 2 - 3 * I2
    if p < tol1:
        # logging.info(f"--- perturbation applied to p: p = {p}")
        p = np.abs(p) + pert1

    q = 27 / 2 * I3 + I1 ** 3 - 9 / 2 * I1 * I2
    if abs(q) < tol2:
        # logging.info(f"--- perturbation applied to q: q = {q}")
        q = q + np.sign(q) * pert2

    # Determine angle phi for calculation of roots
    phi_nom2 = 27 * (1 / 4 * I2 ** 2 * (p - I2) + I3 * (27 / 4 * I3 - q))
    if phi_nom2 < tol3:
        # logging.info(f"--- perturbation applied to phi_nom2: phi_nom2 = {phi_nom2}")
        phi_nom2 = np.abs(phi_nom2) + pert3

    phi = 1 / 3 * np.arctan2(np.sqrt(phi_nom2), q)

    # Calculate polynomial roots
    lambda1 = 1 / 3 * (np.sqrt(p) * 2 * np.cos(phi) + I1)
    # Return polynomial roots (eigenvalues)
    return lambda1
