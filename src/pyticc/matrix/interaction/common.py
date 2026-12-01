"""Shared basis and contraction machinery for scalar interaction potentials."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import prod

import jax
import jax.numpy as jnp
import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.matrix.interaction.projection import (
    kernel_budget_bytes,
    symmetric_weighted_gemm,
    symmetric_weighted_gemm_device,
    use_symmetric_tiles,
    weighted_gemm_device,
)


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class VBasisBF:
    """PES-independent body-fixed basis used to contract a scalar interaction."""

    n_channel: int
    grid_shape: tuple[int, ...]
    channel_indices: dict[int, tuple[int, ...]]
    B_real: dict[int, NDArray[np.float64]]
    B_imag: dict[int, NDArray[np.float64]] | None
    normalization: float = 1.0


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class VBasisDevice:
    """Device-resident BF bases for scalar interaction contraction.

    Members:
        B_real: dict[int, jax.Array] - real weighted basis rows grouped by K
        B_imag: dict[int, jax.Array] | None - optional imaginary basis rows
    """

    B_real: dict[int, jax.Array]
    B_imag: dict[int, jax.Array] | None


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
@jax.jit
def _contract_block_device(B_real: jax.Array, B_imag: jax.Array | None, potential: jax.Array, normalization: float) -> jax.Array:
    """Contract one exact-K scalar interaction block on a JAX device."""
    Vmat = weighted_gemm_device(B_real, potential, B_real)
    if B_imag is not None:
        Vmat += weighted_gemm_device(B_imag, potential, B_imag)
    Vmat *= normalization
    return 0.5 * (Vmat + jnp.swapaxes(Vmat, -2, -1))


# ----------------------------------------------------------------------------------------
def device_basis(basis: VBasisBF, device: JaxDevice) -> VBasisDevice:
    """Copy reusable scalar-interaction bases to one JAX device.

    Inputs:
        basis: VBasisBF - host body-fixed contraction basis
        device: JaxDevice - destination contraction device

    Returns:
        basis_device: VBasisDevice - device-resident basis arrays
    """
    return VBasisDevice(
        B_real={K: jax.device_put(values, device) for K, values in basis.B_real.items()},
        B_imag=None if basis.B_imag is None else {K: jax.device_put(values, device) for K, values in basis.B_imag.items()},
    )


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def contract(
    basis: VBasisBF,
    potential: NDArray[np.float64],
    channel_indices: Sequence[int] | None = None,
) -> NDArray[np.float64]:
    """Contract a scalar potential grid into body-fixed channel matrices.

    Inputs:
        basis: VBasisBF - precomputed geometry-specific interaction basis
        potential: NDArray[np.float64] - scalar or radial-batched potential grid
        channel_indices: Sequence[int] | None - optional complete-basis positions

    Returns:
        Vmat: NDArray[np.float64] - scalar or radial-batched channel matrices
    """
    indices = tuple(range(basis.n_channel)) if channel_indices is None else tuple(channel_indices)
    n_grid = prod(basis.grid_shape)
    values = np.asarray(potential, dtype=np.float64)
    if values.shape == basis.grid_shape or values.shape == (n_grid,):
        batches = values.reshape(1, n_grid)
        batched = False
    elif values.ndim == len(basis.grid_shape) + 1 and values.shape[1:] == basis.grid_shape:
        batches = values.reshape(values.shape[0], n_grid)
        batched = True
    elif values.ndim == 2 and values.shape[1] == n_grid:
        batches = values
        batched = True
    else:
        message = f"Potential grid has shape {values.shape}, but V basis requires {basis.grid_shape} with an optional leading R axis"
        logger.error(message)
        raise ValueError(message)

    global_to_local = {global_index: local_index for local_index, global_index in enumerate(indices)}
    Vmat = np.zeros((batches.shape[0], len(indices), len(indices)), dtype=np.float64)
    budget = kernel_budget_bytes()
    for K, group_indices in basis.channel_indices.items():
        selected = tuple(
            (basis_index, global_to_local[global_index]) for basis_index, global_index in enumerate(group_indices) if global_index in global_to_local
        )
        if not selected:
            continue

        basis_positions, output_positions = zip(*selected, strict=True)
        rows = slice(None) if basis_positions == tuple(range(len(group_indices))) else np.asarray(basis_positions)
        B_real = basis.B_real[K][rows]
        block = symmetric_weighted_gemm(B_real, batches, budget)
        if basis.B_imag is not None:
            B_imag = basis.B_imag[K][rows]
            block += symmetric_weighted_gemm(B_imag, batches, budget)
        positions = np.asarray(output_positions)
        Vmat[:, positions[:, None], positions[None, :]] = basis.normalization * block

    return Vmat if batched else Vmat[0]


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def contract_device(
    basis: VBasisBF,
    basis_device: VBasisDevice,
    potential: NDArray[np.float64] | jax.Array,
    device: JaxDevice,
    channel_indices: Sequence[int] | None = None,
) -> jax.Array:
    """Contract a scalar potential grid into BF channel matrices on a JAX device.

    Inputs:
        basis: VBasisBF - host basis metadata and channel grouping
        basis_device: VBasisDevice - reusable basis arrays on device
        potential: NDArray[np.float64] | jax.Array - scalar or radial-batched
            PES grid on the host or contraction device
        device: JaxDevice - contraction device
        channel_indices: Sequence[int] | None - optional complete-basis positions

    Returns:
        Vmat: jax.Array - symmetric device matrices, optionally preceded by R
    """
    indices = tuple(range(basis.n_channel)) if channel_indices is None else tuple(channel_indices)
    if len(set(indices)) != len(indices) or any(index < 0 or index >= basis.n_channel for index in indices):
        message = "channel_indices must be unique complete-basis positions"
        logger.error(message)
        raise ValueError(message)
    n_grid = prod(basis.grid_shape)
    values = potential if isinstance(potential, jax.Array) else np.asarray(potential, dtype=np.float64)
    if values.shape == basis.grid_shape or values.shape == (n_grid,):
        batches = values.reshape(1, n_grid)
        batched = False
    elif values.ndim == len(basis.grid_shape) + 1 and values.shape[1:] == basis.grid_shape:
        batches = values.reshape(values.shape[0], n_grid)
        batched = True
    elif values.ndim == 2 and values.shape[1] == n_grid:
        batches = values
        batched = True
    else:
        message = f"Potential grid has shape {values.shape}, but V basis requires {basis.grid_shape} with an optional leading R axis"
        logger.error(message)
        raise ValueError(message)

    selected_indices = {global_index: local_index for local_index, global_index in enumerate(indices)}
    potential_device = jax.device_put(batches, device)
    Vmat = jnp.zeros((batches.shape[0], len(indices), len(indices)), dtype=jnp.float64, device=device)
    budget = kernel_budget_bytes()
    for K, group_indices in basis.channel_indices.items():
        selected = tuple(
            (basis_index, selected_indices[global_index])
            for basis_index, global_index in enumerate(group_indices)
            if global_index in selected_indices
        )
        if not selected:
            continue
        basis_positions, output_positions = zip(*selected, strict=True)
        positions = np.asarray(output_positions, dtype=np.int64)
        rows = slice(None) if basis_positions == tuple(range(len(group_indices))) else np.asarray(basis_positions)
        B_real = basis_device.B_real[K][rows]
        B_imag = None if basis_device.B_imag is None else basis_device.B_imag[K][rows]
        if not use_symmetric_tiles(*B_real.shape) and B_real.size * batches.shape[0] * B_real.dtype.itemsize <= budget:
            block = _contract_block_device(B_real, B_imag, potential_device, basis.normalization)
        else:
            block = symmetric_weighted_gemm_device(B_real, potential_device, budget)
            if B_imag is not None:
                block += symmetric_weighted_gemm_device(B_imag, potential_device, budget)
            block *= basis.normalization
        Vmat = Vmat.at[:, positions[:, None], positions[None, :]].set(block)
    return Vmat if batched else Vmat[0]


# ----------------------------------------------------------------------------------------
