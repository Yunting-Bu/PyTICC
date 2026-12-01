from __future__ import annotations

from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TypeAlias, cast

import jax
import jax.numpy as jnp
import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.basis.angle import norm_YjK
from pyticc.basis.channel import Channel, ChannelBasis
from pyticc.basis.monomer import DiabaticDiatomBasis
from pyticc.matrix.interaction.projection import (
    channel_selection,
    kernel_budget_bytes,
    symmetric_weighted_gemm,
    symmetric_weighted_gemm_device,
    weighted_gemm,
    weighted_gemm_bounded_device,
)
from pyticc.pes.diabatic import DiabaticPESWrapper, RadialInput, get_diabatic_potential_grid_atom_diatom
from pyticc.system import MolInnerState

ElectronicK = tuple[int, int]
PotentialArray: TypeAlias = NDArray[np.float64] | jax.Array
_MAX_CONTRACTION_WORKERS = 3
_MAX_CONTRACTION_WORKSPACE_BYTES = 64 * 1024**2


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DiabaticVBasisBF:
    """State-aware atom-diatom bases for diagonal and off-diagonal diabatic-potential contractions."""

    n_channel: int
    n_state: int
    theta: NDArray[np.float64]
    diagonal_grids: tuple[NDArray[np.float64], ...]
    coupling_grid: NDArray[np.float64]
    channel_indices: dict[ElectronicK, tuple[int, ...]]
    B_diagonal: dict[ElectronicK, NDArray[np.float64]]
    B_coupling: dict[ElectronicK, NDArray[np.float64]]


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DiabaticVGridBF:
    """Diabatic-potential values sampled on state-specific diagonal and shared coupling grids."""

    diagonal: tuple[PotentialArray, ...]
    coupling: PotentialArray


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DiabaticVBasisDevice:
    """Device-resident contraction bases for a diabatic atom-diatom interaction.

    Members:
        B_diagonal: dict[ElectronicK, jax.Array] - state-specific PODVR basis rows
        B_coupling: dict[ElectronicK, jax.Array] - shared primitive-DVR basis rows
    """

    B_diagonal: dict[ElectronicK, jax.Array]
    B_coupling: dict[ElectronicK, jax.Array]


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _ContractionTask:
    """One independent electronic-K block contraction."""

    left: NDArray[np.float64]
    weights: NDArray[np.float64]
    right: NDArray[np.float64]
    row_positions: NDArray[np.int64]
    column_positions: NDArray[np.int64]
    symmetric: bool


# ----------------------------------------------------------------------------------------
def _diatomic_inner_state(channel: Channel) -> MolInnerState:
    """Return the unique diatomic inner state from an atom-diatom channel."""
    candidates = tuple(state for state in (channel.mis_X, channel.mis_Y) if state.v is not None)
    if len(candidates) != 1 or candidates[0].electronic_state is None:
        message = "Diabatic atom-diatom channels require exactly one electronically labelled diatomic state"
        logger.error(message)
        raise ValueError(message)
    return candidates[0]


# ----------------------------------------------------------------------------------------
def prepare(
    basis: ChannelBasis,
    diabatic_basis: DiabaticDiatomBasis,
    cos_theta: NDArray[np.float64],
    theta_weights: NDArray[np.float64],
) -> DiabaticVBasisBF:
    r"""Prepare state-specific PODVR bases and shared primitive-DVR coupling bases.

    Diagonal blocks use state-specific PODVR grids; couplings use the common
    primitive DVR grid, matching the TransP/TransD separation in ABCdia.

    Inputs:
        basis: ChannelBasis - electronically labelled atom-diatom channels
        diabatic_basis: DiabaticDiatomBasis - state-specific and shared radial bases
        cos_theta: NDArray[np.float64] - Gauss-Legendre nodes on [-1, 1]
        theta_weights: NDArray[np.float64] - corresponding quadrature weights

    Returns:
        V_basis: DiabaticVBasisBF - precomputed bases and their radial grids
    """
    cos_values = np.asarray(cos_theta, dtype=np.float64)
    weights = np.asarray(theta_weights, dtype=np.float64)
    if cos_values.ndim != 1 or weights.shape != cos_values.shape:
        message = f"Angular nodes and weights must be matching one-dimensional arrays, but got {cos_values.shape} and {weights.shape}"
        logger.error(message)
        raise ValueError(message)
    if np.any(weights < 0.0) or np.any(np.abs(cos_values) > 1.0) or not np.all(np.isfinite(cos_values)) or not np.all(np.isfinite(weights)):
        message = "Angular nodes must be finite and lie in [-1, 1]; weights must be finite and non-negative"
        logger.error(message)
        raise ValueError(message)

    channel_indices: dict[ElectronicK, tuple[int, ...]] = {}
    B_diagonal: dict[ElectronicK, NDArray[np.float64]] = {}
    B_coupling: dict[ElectronicK, NDArray[np.float64]] = {}
    sqrt_weights = np.sqrt(weights)
    angular: dict[tuple[int, int], NDArray[np.float64]] = {}

    for electronic_state in range(diabatic_basis.n_state):
        state_basis = diabatic_basis.state(electronic_state)
        for K in sorted({channel.K for channel in basis}):
            indices = tuple(
                index for index, channel in enumerate(basis) if channel.K == K and _diatomic_inner_state(channel).electronic_state == electronic_state
            )
            if not indices:
                continue

            diagonal_rows = np.empty((len(indices), state_basis.contracted.grids.size * cos_values.size), dtype=np.float64)
            coupling_rows = np.empty((len(indices), state_basis.primitive.grids.size * cos_values.size), dtype=np.float64)
            for local_index, channel_index in enumerate(indices):
                channel = basis[channel_index]
                inner_state = _diatomic_inner_state(channel)
                v = cast(int, inner_state.v)
                j = inner_state.j
                angular_key = (j, K)
                if angular_key not in angular:
                    angular[angular_key] = sqrt_weights * np.asarray(norm_YjK(j, K, cos_values), dtype=np.float64)

                angular_values = angular[angular_key]
                diagonal_rows[local_index] = np.multiply.outer(state_basis.contracted.WF_vj[:, v, j], angular_values).reshape(-1)
                coupling_rows[local_index] = np.multiply.outer(state_basis.primitive.WF_vj[:, v, j], angular_values).reshape(-1)

            key = (electronic_state, K)
            channel_indices[key] = indices
            B_diagonal[key] = np.ascontiguousarray(diagonal_rows)
            B_coupling[key] = np.ascontiguousarray(coupling_rows)

    return DiabaticVBasisBF(
        n_channel=basis.n_channel,
        n_state=diabatic_basis.n_state,
        theta=np.arccos(cos_values),
        diagonal_grids=tuple(state.contracted.grids for state in diabatic_basis.states),
        coupling_grid=diabatic_basis.states[0].primitive.grids,
        channel_indices=channel_indices,
        B_diagonal=B_diagonal,
        B_coupling=B_coupling,
    )


# ----------------------------------------------------------------------------------------
def sample(
    pes: DiabaticPESWrapper,
    R: RadialInput,
    V_basis: DiabaticVBasisBF,
) -> DiabaticVGridBF:
    """Sample diagonal and coupling diabatic-potential elements on their respective radial grids."""
    if pes.n_state != V_basis.n_state:
        message = f"PES has {pes.n_state} electronic states, but the interaction basis has {V_basis.n_state}"
        logger.error(message)
        raise ValueError(message)

    radial_grids = (*V_basis.diagonal_grids, V_basis.coupling_grid)
    radial_sizes = tuple(grid.size for grid in radial_grids)
    combined_grid = np.concatenate(radial_grids)
    combined_potential = get_diabatic_potential_grid_atom_diatom(pes, R, combined_grid, V_basis.theta)
    radial_axis = 1 if np.asarray(R).ndim == 1 else 0
    split_points = np.cumsum(radial_sizes[:-1])
    sampled_grids = np.split(combined_potential, split_points, axis=radial_axis)
    diagonal = tuple(sampled_grids[state][..., state, state] for state in range(V_basis.n_state))
    coupling = sampled_grids[-1]
    return DiabaticVGridBF(diagonal=diagonal, coupling=coupling)


# ----------------------------------------------------------------------------------------
def _as_grid_batch(
    values: PotentialArray,
    expected: tuple[int, ...],
    name: str,
    device: JaxDevice | None,
) -> tuple[PotentialArray, bool]:
    """Validate a PES grid and expose its radial batch axis."""
    if device is None or not isinstance(values, jax.Array):
        raw = np.asarray(values)
        if np.iscomplexobj(raw):
            raise ValueError(f"{name} must contain real values")
        values = np.asarray(raw, dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} contains non-finite values")
    if values.shape == expected:
        return values.reshape((1, *expected)), False
    if values.ndim == len(expected) + 1 and values.shape[1:] == expected:
        return values, True
    raise ValueError(f"{name} has shape {values.shape}, but expected {expected} with an optional leading R axis")


def _potential_batches(
    basis: DiabaticVBasisBF,
    potential: DiabaticVGridBF,
    device: JaxDevice | None,
) -> tuple[tuple[PotentialArray, ...], PotentialArray, bool]:
    """Validate matching grids for all diagonal and coupling PES components."""
    if len(potential.diagonal) != basis.n_state:
        raise ValueError(f"Expected {basis.n_state} diagonal potential grids, but got {len(potential.diagonal)}")
    n_theta, n_state = basis.theta.size, basis.n_state
    n_grid = basis.coupling_grid.size * n_theta
    coupling, batched = _as_grid_batch(
        potential.coupling, (basis.coupling_grid.size, n_theta, n_state, n_state), "Diabatic coupling potential", device
    )
    if isinstance(coupling, np.ndarray) and not np.allclose(coupling, coupling.swapaxes(-2, -1), rtol=1e-12, atol=1e-12):
        raise ValueError("Diabatic coupling potential must be symmetric")
    n_radial = coupling.shape[0]
    diagonals = []
    for state, (values, grid) in enumerate(zip(potential.diagonal, basis.diagonal_grids, strict=True)):
        batch, diagonal_batched = _as_grid_batch(values, (grid.size, n_theta), f"State {state} diagonal potential", device)
        if diagonal_batched != batched or batch.shape[0] != n_radial:
            raise ValueError("Diagonal and coupling potential grids must use the same scalar or radial-batch shape")
        diagonals.append(batch.reshape(n_radial, grid.size * n_theta))
    coupling = coupling.reshape(n_radial, n_grid, n_state, n_state)
    if device is not None:
        return tuple(jax.device_put(batch, device) for batch in diagonals), jax.device_put(coupling, device), batched
    return tuple(diagonals), coupling, batched


def _selected_group(
    group_indices: tuple[int, ...],
    selected_indices: dict[int, int],
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return basis-row and output positions retained from one electronic-K group."""
    selected = tuple((row, selected_indices[index]) for row, index in enumerate(group_indices) if index in selected_indices)
    return (
        np.asarray([row for row, _ in selected], dtype=np.int64),
        np.asarray([position for _, position in selected], dtype=np.int64),
    )


# ----------------------------------------------------------------------------------------
def _block_selections(
    basis: DiabaticVBasisBF,
    indices: tuple[int, ...],
) -> Iterator[tuple[ElectronicK, ElectronicK, NDArray[np.int64] | slice, NDArray[np.int64] | slice, NDArray[np.int64], NDArray[np.int64]]]:
    """Yield diagonal and independent cross-state blocks in each exact K."""
    channel_selection(basis.n_channel, indices)
    selected = {index: position for position, index in enumerate(indices)}
    groups = {}
    for key, group in basis.channel_indices.items():
        rows, positions = _selected_group(group, selected)
        if rows.size:
            groups[key] = (slice(None) if rows.size == len(group) else rows, positions)
    for key, (rows, positions) in groups.items():
        yield key, key, rows, rows, positions, positions
        state, K = key
        for other_state in range(state + 1, basis.n_state):
            other = (other_state, K)
            if other in groups:
                other_rows, other_positions = groups[other]
                yield key, other, rows, other_rows, positions, other_positions


def _contract_weighted_basis(
    left: NDArray[np.float64],
    weights: NDArray[np.float64],
    right: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Contract radial batches as memory-bounded large BLAS matrix products."""
    return weighted_gemm(left, weights, right, min(kernel_budget_bytes(), _MAX_CONTRACTION_WORKSPACE_BYTES))


# ----------------------------------------------------------------------------------------
def device_basis(V_basis: DiabaticVBasisBF, device: JaxDevice) -> DiabaticVBasisDevice:
    """Copy reusable diabatic contraction bases to one JAX device.

    Inputs:
        V_basis: DiabaticVBasisBF - host interaction bases
        device: JaxDevice - destination contraction device

    Returns:
        basis: DiabaticVBasisDevice - device-resident contraction bases
    """
    return DiabaticVBasisDevice(
        B_diagonal={key: jax.device_put(values, device) for key, values in V_basis.B_diagonal.items()},
        B_coupling={key: jax.device_put(values, device) for key, values in V_basis.B_coupling.items()},
    )


# ----------------------------------------------------------------------------------------
def _evaluate_contraction_task(task: _ContractionTask) -> NDArray[np.float64]:
    """Evaluate one electronic-K contraction and enforce diagonal-block symmetry."""
    if task.symmetric:
        return symmetric_weighted_gemm(task.left, task.weights, min(kernel_budget_bytes(), _MAX_CONTRACTION_WORKSPACE_BYTES))
    return _contract_weighted_basis(task.left, task.weights, task.right)


# ----------------------------------------------------------------------------------------
def _evaluate_contraction_tasks(tasks: Sequence[_ContractionTask], batched: bool) -> tuple[NDArray[np.float64], ...]:
    """Evaluate independent electronic-K blocks concurrently for radial batches."""
    if not batched or len(tasks) < 2:
        return tuple(_evaluate_contraction_task(task) for task in tasks)

    worker_count = min(_MAX_CONTRACTION_WORKERS, len(tasks))
    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="pyticc-vmat") as executor:
        return tuple(executor.map(_evaluate_contraction_task, tasks))


# ----------------------------------------------------------------------------------------
def contract(
    V_basis: DiabaticVBasisBF,
    potential: DiabaticVGridBF,
    channel_indices: Sequence[int] | None = None,
) -> NDArray[np.float64]:
    r"""Contract a state-resolved atom-diatom diabatic potential into a body-fixed channel matrix.

    Formula:
        V[c_i,c'_j] = delta[K,K'] sum_g B[c_i,g] V[i,j,g] B[c'_j,g].

    Inputs:
        V_basis: DiabaticVBasisBF - state-aware diagonal and coupling bases
        potential: DiabaticVGridBF - sampled diagonal and full diabatic coupling grids
        channel_indices: Sequence[int] | None - optional complete/CS/NNCC selection

    Returns:
        Vmat: NDArray[np.float64] - symmetric channel matrix, optionally preceded by R
    """
    diagonal, coupling, batched = _potential_batches(V_basis, potential, None)
    weights = cast(tuple[NDArray[np.float64], ...], diagonal)
    coupling = cast(NDArray[np.float64], coupling)
    indices = tuple(range(V_basis.n_channel)) if channel_indices is None else tuple(channel_indices)
    Vmat = np.zeros((coupling.shape[0], len(indices), len(indices)), dtype=np.float64)
    tasks: list[_ContractionTask] = []
    for bra, ket, bra_rows, ket_rows, rows, columns in _block_selections(V_basis, indices):
        if bra == ket:
            B = V_basis.B_diagonal[bra][bra_rows]
            tasks.append(_ContractionTask(B, weights[bra[0]], B, rows, columns, True))
        else:
            left = V_basis.B_coupling[bra][bra_rows]
            right = V_basis.B_coupling[ket][ket_rows]
            tasks.append(_ContractionTask(left, coupling[:, :, bra[0], ket[0]], right, rows, columns, False))

    blocks = _evaluate_contraction_tasks(tasks, batched=batched)
    for task, block in zip(tasks, blocks, strict=True):
        rows = task.row_positions
        columns = task.column_positions
        Vmat[:, rows[:, None], columns[None, :]] = block
        if not task.symmetric:
            Vmat[:, columns[:, None], rows[None, :]] = np.swapaxes(block, -2, -1)

    return Vmat if batched else Vmat[0]


# ----------------------------------------------------------------------------------------
def contract_device(
    V_basis: DiabaticVBasisBF,
    basis_device: DiabaticVBasisDevice,
    potential: DiabaticVGridBF,
    device: JaxDevice,
    channel_indices: Sequence[int] | None = None,
) -> jax.Array:
    r"""Contract a diabatic potential into a channel matrix on one JAX device.

    Formula:
        V[c_i,c'_j] = delta[K,K'] sum_g B[c_i,g] V[i,j,g] B[c'_j,g].

    Inputs:
        V_basis: DiabaticVBasisBF - host metadata for the interaction bases
        basis_device: DiabaticVBasisDevice - reusable basis arrays on device
        potential: DiabaticVGridBF - host PES values for one radial batch
        device: JaxDevice - contraction device
        channel_indices: Sequence[int] | None - optional complete-basis positions

    Returns:
        Vmat: jax.Array - symmetric device channel matrix, optionally preceded by R
    """
    diagonal, coupling, batched = _potential_batches(V_basis, potential, device)
    weights = cast(tuple[jax.Array, ...], diagonal)
    coupling = cast(jax.Array, coupling)
    indices = tuple(range(V_basis.n_channel)) if channel_indices is None else tuple(channel_indices)
    Vmat = jnp.zeros((coupling.shape[0], len(indices), len(indices)), dtype=jnp.float64, device=device)
    budget = kernel_budget_bytes()
    for bra, ket, bra_rows, ket_rows, rows, columns in _block_selections(V_basis, indices):
        if bra == ket:
            B = basis_device.B_diagonal[bra][bra_rows]
            block = symmetric_weighted_gemm_device(B, weights[bra[0]], budget)
        else:
            left = basis_device.B_coupling[bra][bra_rows]
            right = basis_device.B_coupling[ket][ket_rows]
            block = weighted_gemm_bounded_device(left, coupling[:, :, bra[0], ket[0]], right, budget)
        Vmat = Vmat.at[:, rows[:, None], columns[None, :]].set(block)
        if bra != ket:
            Vmat = Vmat.at[:, columns[:, None], rows[None, :]].set(block.swapaxes(-2, -1))
    return Vmat if batched else Vmat[0]


# ----------------------------------------------------------------------------------------
