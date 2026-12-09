from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TypeAlias

import numpy as np
from loguru import logger
from numpy.typing import NDArray

MonomerPES = Callable[[NDArray[np.float64]], NDArray[np.float64]]
InteractionPES = Callable[[float, NDArray[np.float64]], NDArray[np.float64]]
InteractionManyPES = Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]
InteractionManyProcessesPES = Callable[[NDArray[np.float64], NDArray[np.float64], int], NDArray[np.float64]]
RadialInput: TypeAlias = float | Sequence[float] | NDArray[np.float64]


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PESWrapper:
    """
    Monomer and interaction potential-energy surfaces.

    Members:
        interaction: InteractionPES - interaction energy evaluated from coordinates
            with shape (n_coordinate, n_grid), returning shape (n_grid,)
        monomer_X: MonomerPES | None - first monomer potential mapping coordinates
            with shape (n_grid,) to values with shape (n_grid,)
        monomer_Y: MonomerPES | None - second monomer potential mapping coordinates
            with shape (n_grid,) to values with shape (n_grid,)
        interaction_many: InteractionManyPES | None - batched interaction accepting
            R with shape (n_R,) and coordinates with shape (n_coordinate, n_grid),
            returning shape (n_R, n_grid)
    """

    interaction: InteractionPES
    monomer_X: MonomerPES | None = None
    monomer_Y: MonomerPES | None = None
    interaction_many: InteractionManyPES | None = None
    _interaction_many_processes: InteractionManyProcessesPES | None = field(default=None, repr=False, compare=False)
    _close: Callable[[], None] | None = field(default=None, repr=False, compare=False)

    def close(self) -> None:
        """Release persistent resources owned by a compiled PES wrapper."""
        if self._close is not None:
            self._close()


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _validate_processes(processes: int) -> None:
    """Validate the worker-process count requested for one radial batch."""
    if not isinstance(processes, int) or isinstance(processes, bool) or processes < 1:
        message = f"processes must be a positive integer, but got {processes!r}"
        logger.error(message)
        raise ValueError(message)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _evaluate(
    pes: PESWrapper,
    R: RadialInput,
    coordinates: NDArray[np.float64],
    grid_shape: tuple[int, ...],
    *,
    processes: int,
) -> NDArray[np.float64]:
    """
    Dispatch scalar or batched radial PES evaluation and restore tensor-grid axes.

    ``coordinates`` has shape (n_coordinate, n_grid). A scalar R returns
    ``grid_shape``; R with shape (n_R,) returns shape (n_R, *grid_shape).
    """
    _validate_processes(processes)
    radial_points = np.asarray(R, dtype=np.float64)
    if radial_points.ndim == 0:
        values = np.asarray(pes.interaction(float(radial_points), coordinates), dtype=np.float64)
        expected_shape = (coordinates.shape[1],)
        output_shape = grid_shape
    elif radial_points.ndim == 1:
        if radial_points.size == 0:
            values = np.empty((0, coordinates.shape[1]), dtype=np.float64)
        elif pes._interaction_many_processes is not None:
            values = np.asarray(pes._interaction_many_processes(radial_points, coordinates, processes), dtype=np.float64)
        elif pes.interaction_many is None:
            values = np.stack([pes.interaction(float(RR), coordinates) for RR in radial_points])
        else:
            values = np.asarray(pes.interaction_many(radial_points, coordinates), dtype=np.float64)
        expected_shape = (radial_points.size, coordinates.shape[1])
        output_shape = (radial_points.size, *grid_shape)
    else:
        message = f"R must be a scalar or one-dimensional array, but got shape {radial_points.shape}"
        logger.error(message)
        raise ValueError(message)

    if values.shape != expected_shape:
        message = f"Interaction PES returned shape {values.shape}, but expected {expected_shape}"
        logger.error(message)
        raise ValueError(message)
    return values.reshape(output_shape)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def get_Vgrid_atom_diatom(
    pes: PESWrapper,
    R: RadialInput,
    r: NDArray[np.float64],
    theta: NDArray[np.float64],
    *,
    processes: int = 1,
) -> NDArray[np.float64]:
    """
    Evaluate an atom-diatom interaction PES on tensor-product internal grids.

    Inputs:
        pes: PESWrapper - atom-diatom potential-energy surfaces
        R: float | Sequence[float] | NDArray[np.float64] - scalar separation or
            separations with shape (n_R,) in atomic units
        r: NDArray[np.float64] - diatomic bond-length grids in atomic units, shape
            (n_r,)
        theta: NDArray[np.float64] - Jacobi-angle grids in radians, shape
            (n_theta,)
        processes: int - temporary Fortran worker processes for a radial batch

    Returns:
        V: NDArray[np.float64] - interaction grid with shape (n_r, n_theta) for
            scalar R, or (n_R, n_r, n_theta) for batched R
    """
    grids = np.meshgrid(r, theta, indexing="ij")
    coordinates = np.asfortranarray(np.stack(tuple(grid.reshape(-1) for grid in grids)))
    return _evaluate(pes, R, coordinates, grids[0].shape, processes=processes)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def get_Vgrid_atom_diatom_electric_sf(
    pes: PESWrapper,
    R: RadialInput,
    r: NDArray[np.float64],
    gamma: NDArray[np.float64],
    *,
    processes: int = 1,
) -> NDArray[np.float64]:
    """
    Evaluate an atom-diatom interaction PES on an SF angular geometry grid.

    Inputs:
        pes: PESWrapper - atom-diatom potential-energy surfaces
        R: RadialInput - scalar separation or separations with shape (n_R,)
            in atomic units
        r: NDArray[np.float64] - diatomic PODVR bond-length grids in atomic
            units, shape (n_r,)
        gamma: NDArray[np.float64] - Jacobi angles in radians with arbitrary
            angular tensor shape (n_theta_r,n_theta_R,n_delta)
        processes: int - temporary Fortran worker processes for a radial batch

    Returns:
        V: NDArray[np.float64] - interaction grid with shape
            (n_r,*gamma.shape) for scalar R, or the same shape preceded by n_R
    """
    radial_grid = np.asarray(r, dtype=np.float64)
    angle_grid = np.asarray(gamma, dtype=np.float64)
    grid_shape = (radial_grid.size, *angle_grid.shape)
    radial_coordinates = np.broadcast_to(radial_grid.reshape((-1, *(1 for _ in angle_grid.shape))), grid_shape)
    angular_coordinates = np.broadcast_to(angle_grid[None, ...], grid_shape)
    coordinates = np.asfortranarray(np.stack((radial_coordinates.reshape(-1), angular_coordinates.reshape(-1))))
    return _evaluate(pes, R, coordinates, grid_shape, processes=processes)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def get_Vgrid_atom_triatom(
    pes: PESWrapper,
    R: RadialInput,
    r_1: NDArray[np.float64],
    r_2: NDArray[np.float64],
    theta_1: NDArray[np.float64],
    theta_2: NDArray[np.float64],
    phi: NDArray[np.float64],
    *,
    processes: int = 1,
) -> NDArray[np.float64]:
    """
    Evaluate an atom-triatom interaction PES on tensor-product internal grids.

    Inputs:
        pes: PESWrapper - atom-triatom potential-energy surfaces
        R: float | Sequence[float] | NDArray[np.float64] - scalar separation or
            separations with shape (n_R,) in atomic units
        r_1: NDArray[np.float64] - first triatomic radial grid, shape (n_r1,)
        r_2: NDArray[np.float64] - second triatomic radial grid, shape (n_r2,)
        theta_1: NDArray[np.float64] - triatomic bend grids in radians, shape
            (n_theta_1,)
        theta_2: NDArray[np.float64] - polar grids of the corrected Radau
            bisector-z MF axis relative to R, in radians, shape (n_theta_2,)
        phi: NDArray[np.float64] - rotations of the molecular plane about the
            corrected bisector-z MF axis, in radians, shape (n_phi,)
        processes: int - temporary Fortran worker processes for a radial batch

    Returns:
        V: NDArray[np.float64] - interaction grid with shape
            (n_r1, n_r2, n_theta_1, n_theta_2, n_phi) for scalar R, or the same
            shape preceded by n_R for batched R
    """
    grids = np.meshgrid(r_1, r_2, theta_1, theta_2, phi, indexing="ij")
    coordinates = np.asfortranarray(np.stack(tuple(grid.reshape(-1) for grid in grids)))
    return _evaluate(pes, R, coordinates, grids[0].shape, processes=processes)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def get_Vgrid_diatom_diatom(
    pes: PESWrapper,
    R: RadialInput,
    r_X: NDArray[np.float64],
    r_Y: NDArray[np.float64],
    theta_X: NDArray[np.float64],
    theta_Y: NDArray[np.float64],
    phi: NDArray[np.float64],
    *,
    processes: int = 1,
) -> NDArray[np.float64]:
    """
    Evaluate a diatom-diatom interaction PES on tensor-product internal grids.

    Inputs:
        pes: PESWrapper - diatom-diatom potential-energy surfaces
        R: float | Sequence[float] | NDArray[np.float64] - scalar separation or
            separations with shape (n_R,) in atomic units
        r_X: NDArray[np.float64] - first diatom bond-length grids, shape (n_r_X,)
        r_Y: NDArray[np.float64] - second diatom bond-length grids, shape (n_r_Y,)
        theta_X: NDArray[np.float64] - first polar-angle grids, shape (n_theta_X,)
        theta_Y: NDArray[np.float64] - second polar-angle grids, shape (n_theta_Y,)
        phi: NDArray[np.float64] - dihedral-angle grids, shape (n_phi,)
        processes: int - temporary Fortran worker processes for a radial batch

    Returns:
        V: NDArray[np.float64] - interaction grid with shape
            (n_r_X, n_r_Y, n_theta_X, n_theta_Y, n_phi) for scalar R, or the same
            shape preceded by n_R for batched R
    """
    grids = np.meshgrid(r_X, r_Y, theta_X, theta_Y, phi, indexing="ij")
    coordinates = np.asfortranarray(np.stack(tuple(grid.reshape(-1) for grid in grids)))
    return _evaluate(pes, R, coordinates, grids[0].shape, processes=processes)


# ----------------------------------------------------------------------------------------
def get_Vgrid_triatom_diatom(
    pes: PESWrapper,
    R: RadialInput,
    r_1: NDArray[np.float64],
    r_2: NDArray[np.float64],
    theta: NDArray[np.float64],
    beta_X: NDArray[np.float64],
    gamma_X: NDArray[np.float64],
    r_3: NDArray[np.float64],
    alpha_Y: NDArray[np.float64],
    beta_Y: NDArray[np.float64],
    *,
    processes: int = 1,
    workspace_memory_mb: float = 256.0,
) -> NDArray[np.float64]:
    r"""Evaluate an ``ABC+DE`` interaction without materializing coordinate meshes.

    Formula:
        The PES receives BAST coordinates in the fixed order

        ``q = (r1,r2,theta,beta_X,gamma_X,r3,alpha_Y,beta_Y)``

        at every point of their tensor product. Coordinate columns are evaluated
        with the four monomer-internal coordinates grouped together so a PES may
        reuse orientation-independent work. Results are scattered back to the
        documented C-ordered tensor shape. Angles are in radians, distances in
        bohr, and the PES output is in Hartree.

    Inputs:
        pes: PESWrapper - scalar triatom-diatom interaction PES
        R: RadialInput - scalar separation or one-dimensional radial batch in bohr
        r_1, r_2: NDArray[np.float64] - ABC Radau radial nodes
        theta: NDArray[np.float64] - ABC bend nodes in radians
        beta_X, gamma_X: NDArray[np.float64] - ABC orientation nodes in radians
        r_3: NDArray[np.float64] - DE bond-length nodes in bohr
        alpha_Y, beta_Y: NDArray[np.float64] - DE orientation nodes in radians
        processes: int - temporary PES worker processes for a radial batch
        workspace_memory_mb: float - coordinate and PES-evaluation workspace target

    Returns:
        V: NDArray[np.float64] - interaction values with shape
            ``(n_r1,n_r2,n_theta,n_beta_X,n_gamma_X,n_r3,n_alpha_Y,n_beta_Y)``
            for scalar R, or the same shape preceded by ``n_R``
    """
    if not np.isfinite(workspace_memory_mb) or workspace_memory_mb <= 0.0:
        raise ValueError("workspace_memory_mb must be positive and finite")
    axes = tuple(np.asarray(values, dtype=np.float64) for values in (r_1, r_2, theta, beta_X, gamma_X, r_3, alpha_Y, beta_Y))
    if any(values.ndim != 1 or values.size == 0 for values in axes):
        raise ValueError("Triatom-diatom coordinate axes must be non-empty one-dimensional arrays")

    radial_points = np.asarray(R, dtype=np.float64)
    if radial_points.ndim > 1:
        raise ValueError(f"R must be scalar or one-dimensional, but got shape {radial_points.shape}")
    radial_size = 1 if radial_points.ndim == 0 else radial_points.size
    grid_shape = tuple(values.size for values in axes)
    n_grid = int(np.prod(grid_shape, dtype=np.int64))
    output = np.empty((radial_size, n_grid), dtype=np.float64)
    bytes_per_point = 8 * (len(axes) + 2 * max(1, radial_size))
    tile_size = max(1, min(n_grid, int(workspace_memory_mb * 1024**2 // bytes_per_point)))
    traversal_order = (0, 1, 2, 5, 3, 4, 6, 7)
    traversal_shape = tuple(grid_shape[index] for index in traversal_order)
    inverse_traversal_order = tuple(traversal_order.index(index) for index in range(len(axes)))

    for start in range(0, n_grid, tile_size):
        stop = min(n_grid, start + tile_size)
        flat = np.arange(start, stop, dtype=np.int64)
        traversal_positions = np.unravel_index(flat, traversal_shape)
        positions = tuple(traversal_positions[index] for index in inverse_traversal_order)
        coordinates = np.asfortranarray(np.stack([axis[index] for axis, index in zip(axes, positions, strict=True)]))
        tile = _evaluate(pes, R, coordinates, (stop - start,), processes=processes)
        output_positions = np.ravel_multi_index(positions, grid_shape)
        output[:, output_positions] = tile.reshape(radial_size, stop - start)

    if radial_points.ndim == 0:
        return output[0].reshape(grid_shape)
    return output.reshape(radial_size, *grid_shape)


# ----------------------------------------------------------------------------------------
