"""Dense, packed and sparse quadrature projections for field-free interactions."""

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from typing import TypeAlias, TypeVar

import jax
import jax.numpy as jnp
import numpy as np

from pyticc._typing import JaxDevice

_SYMMETRIC_TILE = 192
_Matrix = TypeVar("_Matrix", np.ndarray, jax.Array)
_RUNTIME_WORKSPACE_BYTES: ContextVar[int | None] = ContextVar("pyticc_interaction_workspace_bytes", default=None)


@contextmanager
def interaction_workspace(maximum_bytes: int | None) -> Iterator[None]:
    """Temporarily cap interaction-contraction scratch in this context.

    Inputs:
        maximum_bytes: int | None - positive runtime cap, or None for the
            configured standalone contraction budget
    """
    if maximum_bytes is not None and maximum_bytes < 1:
        raise ValueError("Interaction workspace must be positive")
    token = _RUNTIME_WORKSPACE_BYTES.set(maximum_bytes)
    try:
        yield
    finally:
        _RUNTIME_WORKSPACE_BYTES.reset(token)


def kernel_budget_bytes() -> int:
    """Return the positive scratch budget for a quadrature contraction, in bytes."""
    budget = float(os.environ.get("PYTICC_KERNEL_BUDGET_MB", "64"))
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError("PYTICC_KERNEL_BUDGET_MB must be finite and positive")
    configured = max(1, int(budget * 1024**2))
    runtime = _RUNTIME_WORKSPACE_BYTES.get()
    return configured if runtime is None else min(configured, runtime)


def weighted_gemm(left: np.ndarray, weights: np.ndarray, right: np.ndarray, budget: int) -> np.ndarray:
    r"""Project a batch of diagonal grid operators in bounded BLAS calls.

    Formula:
        result[R,i,j] = sum_g left[i,g] weights[R,g] right[j,g].
        g spans the common quadrature grid. The caller supplies quadrature
        weights and any bra conjugation in the dimensionless basis rows;
        result has the energy units of weights.

    Inputs:
        left, right: arrays - basis rows, shapes (n_left,n_grid), (n_right,n_grid)
        weights: array - diagonal PES values, shape (n_R,n_grid)
        budget: int - target weighted-basis scratch in bytes

    Returns:
        result: array - shape (n_R,n_left,n_right)
    """
    dtype = np.result_type(left, weights, right)
    n_radial, n_grid = weights.shape
    n_left, n_right = left.shape[0], right.shape[0]
    result = np.empty((n_radial, n_left, n_right), dtype=dtype)
    if result.size == 0:
        return result
    if n_grid == 0:
        result.fill(0)
        return result
    grid_chunk = max(1, min(n_grid, budget // (n_left * dtype.itemsize)))
    radial_chunk = max(1, budget // (n_left * grid_chunk * dtype.itemsize))
    if grid_chunk < n_grid:
        result.fill(0)
    workspace = np.empty((min(n_radial, radial_chunk), n_left, grid_chunk), dtype=dtype)
    for first in range(0, n_radial, radial_chunk):
        stop = min(first + radial_chunk, n_radial)
        output = result[first:stop].reshape(-1, n_right)
        for start in range(0, n_grid, grid_chunk):
            end = min(start + grid_chunk, n_grid)
            weighted = workspace.reshape(-1)[: (stop - first) * n_left * (end - start)].reshape(stop - first, n_left, end - start)
            np.multiply(left[None, :, start:end], weights[first:stop, None, start:end], out=weighted)
            rows = weighted.reshape(-1, end - start)
            if grid_chunk == n_grid:
                np.matmul(rows, right.T, out=output)
            else:
                output += rows @ right[:, start:end].T
    return result


@jax.jit
def weighted_gemm_device(left: jax.Array, weights: jax.Array, right: jax.Array) -> jax.Array:
    r"""Evaluate sum_g left[i,g] weights[R,g] right[j,g] as one GEMM.

    Inputs:
        left, right: arrays - dimensionless weighted basis rows (channel,g)
        weights: array - PES values (R,g) in Hartree

    Returns:
        result: array - Hartree matrix batch (R,left_channel,right_channel)
    """
    rows = (weights[:, None, :] * left[None, :, :]).reshape(weights.shape[0] * left.shape[0], left.shape[1])
    return (rows @ right.T).reshape(weights.shape[0], left.shape[0], right.shape[0])


def weighted_gemm_bounded_device(left: jax.Array, weights: jax.Array, right: jax.Array, budget: int) -> jax.Array:
    """Apply the device projection in radial/grid chunks when scratch exceeds budget."""
    n_radial, n_grid = weights.shape
    row_bytes = max(1, left.shape[0] * np.result_type(left.dtype, weights.dtype, right.dtype).itemsize)
    grid_chunk = max(1, min(n_grid, budget // row_bytes))
    radial_chunk = max(1, budget // (row_bytes * grid_chunk))
    if n_radial <= radial_chunk and n_grid <= grid_chunk:
        return weighted_gemm_device(left, weights, right)

    device = next(iter(left.devices()))
    result = jnp.zeros((n_radial, left.shape[0], right.shape[0]), dtype=jnp.result_type(left, weights, right), device=device)
    for start in range(0, n_radial, radial_chunk):
        stop = min(start + radial_chunk, n_radial)
        block = None
        for first in range(0, n_grid, grid_chunk):
            last = min(first + grid_chunk, n_grid)
            part = weighted_gemm_device(left[:, first:last], weights[start:stop, first:last], right[:, first:last])
            block = part if block is None else block + part
            if grid_chunk < n_grid:
                block.block_until_ready()
        if block is not None:
            result = result.at[start:stop].set(block)
            result.block_until_ready()
    return result


def use_symmetric_tiles(n_channel: int, n_grid: int) -> bool:
    """Select block-triangular GEMM for large channel and quadrature dimensions."""
    return n_channel >= 2 * _SYMMETRIC_TILE and n_grid >= _SYMMETRIC_TILE


def _symmetric_tiles(n_channel: int) -> Iterator[tuple[int, int]]:
    """Yield row tiles and the last column of each lower-triangle panel."""
    for start in range(0, n_channel, _SYMMETRIC_TILE):
        yield start, min(start + _SYMMETRIC_TILE, n_channel)


def _symmetrize(block: _Matrix) -> _Matrix:
    return 0.5 * (block + block.swapaxes(-1, -2))


def symmetric_weighted_gemm(basis: np.ndarray, weights: np.ndarray, budget: int) -> np.ndarray:
    r"""Project a real diagonal operator using only the block lower triangle.

    Formula:
        result[R,i,j] = sum_g B[i,g] W[R,g] B[j,g].
        g indexes the common internal quadrature grid, B includes the
        quadrature weights in the basis normalization, and W is in Hartree.
        W may have either sign. Off-diagonal channel tiles are transposed
        into the upper triangle and diagonal tiles are symmetrized.

    Inputs:
        basis: array - real weighted basis rows, shape (n_channel,n_grid)
        weights: array - real PES batch, shape (n_R,n_grid)
        budget: int - weighted-basis scratch target in bytes

    Returns:
        result: array - symmetric Hartree matrices (n_R,n_channel,n_channel)
    """
    n_channel = basis.shape[0]
    if not use_symmetric_tiles(*basis.shape):
        return _symmetrize(weighted_gemm(basis, weights, basis, budget))
    result = np.empty((weights.shape[0], n_channel, n_channel), dtype=np.result_type(basis, weights))
    for start, stop in _symmetric_tiles(n_channel):
        panel = weighted_gemm(basis[start:stop], weights, basis[:stop], budget)
        result[:, start:stop, :start] = panel[:, :, :start]
        result[:, :start, start:stop] = panel[:, :, :start].swapaxes(-1, -2)
        result[:, start:stop, start:stop] = _symmetrize(panel[:, :, start:stop])
    return result


@partial(jax.jit, donate_argnums=(0,), static_argnames=("start", "stop"))
def _store_symmetric_panel(result: jax.Array, panel: jax.Array, start: int, stop: int) -> jax.Array:
    result = result.at[:, start:stop, :start].set(panel[:, :, :start])
    result = result.at[:, :start, start:stop].set(panel[:, :, :start].swapaxes(-1, -2))
    return result.at[:, start:stop, start:stop].set(_symmetrize(panel[:, :, start:stop]))


def symmetric_weighted_gemm_device(basis: jax.Array, weights: jax.Array, budget: int) -> jax.Array:
    """Evaluate the symmetric weighted projection on the resident JAX device."""
    n_channel = basis.shape[0]
    if not use_symmetric_tiles(*basis.shape):
        return _symmetrize(weighted_gemm_bounded_device(basis, weights, basis, budget))
    device = next(iter(basis.devices()))
    result = jnp.zeros((weights.shape[0], n_channel, n_channel), dtype=jnp.result_type(basis, weights), device=device)
    for start, stop in _symmetric_tiles(n_channel):
        panel = weighted_gemm_bounded_device(basis[start:stop], weights, basis[:stop], budget)
        result = _store_symmetric_panel(result, panel, start, stop)
    return result


def channel_selection(n_channel: int, indices: tuple[int, ...]) -> None:
    """Validate an ordered selection of complete-basis channel positions."""
    if len(set(indices)) != len(indices) or any(index < 0 or index >= n_channel for index in indices):
        raise ValueError("channel_indices must be unique complete-basis positions")


def packed_positions(n_channel: int, indices: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map the selected lower triangle to the complete packed lower triangle."""
    channel_selection(n_channel, indices)
    rows, columns = np.tril_indices(len(indices))
    selected = np.asarray(indices, dtype=np.int64)
    high = np.maximum(selected[rows], selected[columns])
    low = np.minimum(selected[rows], selected[columns])
    return rows, columns, high * (high + 1) // 2 + low


def packed_projection(values: np.ndarray, kernel: np.ndarray, n_channel: int, indices: tuple[int, ...]) -> np.ndarray:
    r"""Project PES batches into symmetric or Hermitian channel matrices.

    Formula:
        V[R,i,j] = sum_g values[R,g] kernel[g,p(i,j)] for i >= j in
        the complete basis. p is the packed lower-triangular index.
        The upper triangle is its conjugate transpose. For complex
        kernels, a reordered pair uses the conjugate of its stored entry.
        The flattened index g may include PES components as well as grid
        points. Quadrature weights and normalized amplitudes are in kernel.

    Inputs:
        values: array - Hartree PES batches, shape (n_R,n_grid_components)
        kernel: array - dimensionless pair kernel, shape (n_grid_components,n_pair)
        n_channel: int - number of channels in the complete basis
        indices: tuple - requested complete-basis positions in output order

    Returns:
        matrix: array - Hartree, shape (n_R,n_selected,n_selected)
    """
    rows, columns, packed = packed_positions(n_channel, indices)
    selected = indices != tuple(range(n_channel))
    projected = values @ (kernel[:, packed] if selected else kernel)
    if np.iscomplexobj(projected):
        positions = np.asarray(indices, dtype=np.int64)
        reversed_pairs = positions[rows] < positions[columns]
        projected[:, reversed_pairs] = projected[:, reversed_pairs].conj()
        projected[:, rows == columns] = projected[:, rows == columns].real
    matrix = np.empty((values.shape[0], len(indices), len(indices)), dtype=projected.dtype)
    matrix[:, rows, columns] = projected
    matrix[:, columns, rows] = projected.conj()
    return matrix


@partial(jax.jit, static_argnames=("n_selected",))
def _assemble_packed_device(
    values: jax.Array,
    kernel: jax.Array,
    rows: jax.Array,
    columns: jax.Array,
    reversed_pairs: jax.Array,
    n_selected: int,
) -> jax.Array:
    projected = values @ kernel
    if jnp.issubdtype(projected.dtype, jnp.complexfloating):
        projected = jnp.where(reversed_pairs, projected.conj(), projected)
        projected = jnp.where(rows == columns, projected.real, projected)
    matrix = jnp.zeros((values.shape[0], n_selected, n_selected), dtype=projected.dtype)
    matrix = matrix.at[:, rows, columns].set(projected)
    return matrix.at[:, columns, rows].set(projected.conj())


def packed_projection_device(values: jax.Array, kernel: jax.Array, n_channel: int, indices: tuple[int, ...]) -> jax.Array:
    """Apply :func:`packed_projection` with a resident JAX kernel and PES batch."""
    rows, columns, packed = packed_positions(n_channel, indices)
    positions = np.asarray(indices, dtype=np.int64)
    selected_kernel = kernel if indices == tuple(range(n_channel)) else kernel[:, packed]
    return _assemble_packed_device(values, selected_kernel, rows, columns, positions[rows] < positions[columns], len(indices))


ElectronicKey: TypeAlias = tuple[int, ...]
Array: TypeAlias = np.ndarray | jax.Array
ProjectionTerm: TypeAlias = tuple[ElectronicKey, ElectronicKey, int, int | None, np.ndarray | float]


@dataclass(frozen=True)
class AmplitudeGroup:
    """One occupied electronic component in a selected helicity block.

    Members:
        positions: array - channel row positions within the K block
        rows: tuple - weighted, dimensionless grid amplitudes at those positions
    """

    positions: np.ndarray
    rows: tuple[np.ndarray, ...]


def amplitude_groups(
    amplitudes: list[dict[ElectronicKey, np.ndarray]], two_K: np.ndarray, indices: tuple[int, ...]
) -> Iterator[tuple[np.ndarray, dict[ElectronicKey, AmplitudeGroup]]]:
    """Group selected channel rows by K and occupied primitive component."""
    helicities = two_K[np.asarray(indices, dtype=np.int64)]
    for helicity in np.unique(helicities):
        positions = np.flatnonzero(helicities == helicity)
        grouped: dict[ElectronicKey, list[tuple[int, np.ndarray]]] = {}
        for local, output in enumerate(positions):
            for key, row in amplitudes[indices[output]].items():
                grouped.setdefault(key, []).append((local, row))
        groups = {}
        for key, values in grouped.items():
            local, rows = zip(*values, strict=True)
            groups[key] = AmplitudeGroup(np.asarray(local), rows)
        yield positions, groups


@partial(jax.jit, donate_argnums=(0,))
def _scalar_update(block, positions, rows, weights):
    projected = weighted_gemm_device(rows.real, weights, rows.real)
    projected += weighted_gemm_device(rows.imag, weights, rows.imag)
    return block.at[:, positions[:, None], positions[None, :]].add(projected, unique_indices=True)


@jax.jit
def _scalar_kernel_chunk_device(amplitudes_ri: jax.Array, weights: jax.Array) -> jax.Array:
    """Contract a grid chunk (g_chunk, n_block, n_cols) into (n_R, n_block, n_block)."""
    kernel = jnp.matmul(amplitudes_ri, amplitudes_ri.swapaxes(-1, -2))
    n_grid_chunk, n_block, _ = kernel.shape
    return (weights @ kernel.reshape(n_grid_chunk, n_block * n_block)).reshape(weights.shape[0], n_block, n_block)


@partial(jax.jit, donate_argnums=(0,), static_argnames=("real_reflection",))
def _electronic_update(block, bra, ket, left, right, values, components, mirrors, projectors, real_reflection):
    weights = jnp.einsum("rgt,tg->rg", values[:, :, components], projectors)
    projected = weighted_gemm_device(left, weights, right)
    if real_reflection:
        projected = projected.real * 2
    elif mirrors is not None:
        mirror_weights = jnp.einsum("rgt,tg->rg", values[:, :, mirrors].conj(), projectors)
        projected += weighted_gemm_device(left, mirror_weights, right).conj()
    return block.at[:, bra[:, None], ket[None, :]].add(projected, unique_indices=True)


def project_amplitudes(
    amplitudes: list[dict[ElectronicKey, np.ndarray]],
    two_K: np.ndarray,
    indices: tuple[int, ...],
    batches: Array,
    normalization: float,
    electronic_terms: Callable[[tuple[ElectronicKey, ...]], Iterator[ProjectionTerm]] | None = None,
    device: JaxDevice | None = None,
    *,
    real: bool = False,
) -> Array:
    r"""Project a scalar or electronic PES using the occupied amplitude rows.

    Formula:
        V[R,i,j] = delta(K_i,K_j) normalization sum_(t,g)
           [W[R,g,e_t] F[i,j,t,g] + W[R,g,m_t] conj(F[i,j,t,g])],
        F[i,j,t,g] = conj(A[i,bra_t,g]) Q[t,g] A[j,ket_t,g].
        The second summand is omitted for terms without a mirror. For a
        scalar surface use Re(F) and match identical primitive keys, with
        Q=1. A includes the system's discrete quadrature weights, Q is
        dimensionless, and V has the energy units of W. Each angular-only Q
        repeats over the leading internal radial grid axes.

    Inputs:
        amplitudes: list - sparse weighted rows indexed by channel and primitive key
        two_K: array - twice the channel helicity
        indices: tuple - selected channels in output order
        batches: array - PES, shape (n_R,n_grid) or (n_R,n_grid,n_electronic)
        normalization: float - quadrature normalization including any reflection factor
        electronic_terms: callable or None - yields bra/ket keys, PES component,
            optional reflected PES component and angular projector for each term
        device: JaxDevice or None - JAX device, or NumPy CPU execution
        real: bool - use real storage for entirely real amplitudes and operators

    Returns:
        matrix: array - symmetric/Hermitian energy matrices (n_R,n_selected,n_selected)
    """
    n_radial, n_grid = batches.shape[:2]
    dtype = np.float64 if electronic_terms is None or real else np.complex128
    budget = kernel_budget_bytes()
    n_selected = len(indices)
    matrix = (
        np.zeros((n_radial, n_selected, n_selected), dtype=dtype)
        if device is None
        else jnp.zeros((n_radial, n_selected, n_selected), dtype=dtype, device=device)
    )
    if not n_radial or not n_grid:
        return matrix
    for positions, groups in amplitude_groups(amplitudes, two_K, indices):
        if not groups:
            continue
        terms = {}
        if electronic_terms is not None:
            for bra, ket, component, mirror, projector in electronic_terms(tuple(groups)):
                terms.setdefault((bra, ket), []).append((component, mirror, projector))
        row_count = sum(len(group.rows) for group in groups.values())
        max_rows = max(len(group.rows) for group in groups.values())
        n_components = batches.shape[2] if electronic_terms is not None else 1
        term_count = max((len(entries) for entries in terms.values()), default=0)
        radial_chunk = max(1, min(n_radial, budget // (32 * (max_rows + term_count + n_components))))
        grid_chunk = max(1, min(n_grid, budget // (32 * (row_count + term_count + radial_chunk * (max_rows + term_count + n_components)))))
        n_block = len(positions)
        rr, cc = np.tril_indices(n_block)
        if electronic_terms is None:
            # Fast grid-chunked kernel contraction when summing over multiple occupied components
            # across multiple radial points: reduces O(n_R * n_cols * n_block^2 * n_grid) to
            # O((n_cols + n_R) * n_block^2 * n_grid) via two contiguous BLAS GEMMs per grid chunk.
            key_specs: list[tuple[np.ndarray, tuple[np.ndarray, ...], bool]] = [
                (group.positions, group.rows, any(np.iscomplexobj(r) for r in group.rows)) for group in groups.values()
            ]
            n_cols = sum(2 if is_cplx else 1 for _, _, is_cplx in key_specs)
            use_kernel_order = n_radial >= 2 and n_cols >= 4 and (n_radial * n_cols > n_radial + n_cols)
            if use_kernel_order:
                bytes_per_g = max(1, 8 * n_block * n_block + 8 * n_block * n_cols)
                g_chunk = max(1, min(n_grid, budget // bytes_per_g))
                block = (
                    np.zeros((n_radial, n_block, n_block), dtype=dtype)
                    if device is None
                    else jnp.zeros((n_radial, n_block, n_block), dtype=dtype, device=device)
                )
                weights_all = (
                    np.asarray(batches, dtype=np.float64) if device is None else jax.device_put(jnp.asarray(batches, dtype=jnp.float64), device)
                )
                for first in range(0, n_grid, g_chunk):
                    last = min(first + g_chunk, n_grid)
                    gc = last - first
                    amp_ri = np.zeros((gc, n_block, n_cols), dtype=np.float64)
                    col = 0
                    for loc, grp_rows, is_cplx in key_specs:
                        stacked = np.stack([row[first:last] for row in grp_rows], axis=0)
                        if is_cplx:
                            amp_ri[:, loc, col] = stacked.real.T
                            amp_ri[:, loc, col + 1] = stacked.imag.T
                            col += 2
                        else:
                            amp_ri[:, loc, col] = stacked.T
                            col += 1
                    if device is None:
                        kernel = np.matmul(amp_ri, amp_ri.swapaxes(-1, -2))
                        block += (weights_all[:, first:last] @ kernel.reshape(gc, n_block * n_block)).reshape(n_radial, n_block, n_block)
                    else:
                        amp_dev = jax.device_put(amp_ri, device)
                        block = block + _scalar_kernel_chunk_device(amp_dev, weights_all[:, first:last])
                block = 0.5 * (block + block.swapaxes(-1, -2))
                if normalization != 1.0:
                    block = block * normalization
                if device is None:
                    matrix[:, positions[:, None], positions[None, :]] = block
                else:
                    matrix = matrix.at[:, positions[:, None], positions[None, :]].set(block)
                continue
        for radial in range(0, n_radial, radial_chunk):
            stop = min(radial + radial_chunk, n_radial)
            shape = (stop - radial, n_block, n_block)
            block = np.zeros(shape, dtype=dtype) if device is None else jnp.zeros(shape, dtype=dtype, device=device)
            for first in range(0, n_grid, grid_chunk):
                last = min(first + grid_chunk, n_grid)
                rows = {key: np.stack([row[first:last] for row in group.rows]) for key, group in groups.items()}
                values = batches[radial:stop, first:last]
                if device is not None:
                    rows = {key: jax.device_put(row, device) for key, row in rows.items()}
                if electronic_terms is None:
                    weights = np.asarray(values) if device is None else jax.device_put(values, device)
                    for key, row in rows.items():
                        loc = groups[key].positions
                        if device is None:
                            contribution = weighted_gemm(row.real, weights, row.real, budget)
                            contribution += weighted_gemm(row.imag, weights, row.imag, budget)
                            block[:, loc[:, None], loc[None, :]] += contribution
                        else:
                            block = _scalar_update(block, loc, row, weights)
                else:
                    angular = np.arange(first, last)
                    conjugated = {key: row.conj() for key, row in rows.items()}
                    if device is not None:
                        values = jax.device_put(values, device)
                    for (bra, ket), entries in terms.items():
                        left, right = conjugated[bra], rows[ket]
                        components = np.asarray([entry[0] for entry in entries])
                        mirrors = tuple(entry[1] for entry in entries)
                        projectors = np.stack([q[angular % q.size] if isinstance(q, np.ndarray) else np.full(angular.size, q) for _, _, q in entries])
                        reflected = mirrors[0] is not None
                        real_reflection = (
                            reflected
                            and not np.issubdtype(batches.dtype, np.complexfloating)
                            and all(component == mirror for component, mirror, _ in entries)
                        )
                        bra_positions, ket_positions = groups[bra].positions, groups[ket].positions
                        if device is None:
                            primary = np.einsum("rgt,tg->rg", values[:, :, components], projectors)
                            projected = weighted_gemm(left, primary, right, budget)
                            if real_reflection:
                                projected = 2 * projected.real
                            elif reflected:
                                mirror_weights = np.einsum("rgt,tg->rg", values[:, :, np.asarray(mirrors)].conj(), projectors)
                                projected += weighted_gemm(left, mirror_weights, right, budget).conj()
                            block[:, bra_positions[:, None], ket_positions[None, :]] += projected
                        else:
                            block = _electronic_update(
                                block,
                                bra_positions,
                                ket_positions,
                                left,
                                right,
                                values,
                                components,
                                np.asarray(mirrors) if reflected and not real_reflection else None,
                                jax.device_put(projectors, device),
                                real_reflection,
                            )
                if device is not None and grid_chunk < n_grid:
                    block.block_until_ready()
            triangle = normalization * block[:, rr, cc]
            if device is None:
                triangle[:, rr == cc] = triangle[:, rr == cc].real
                matrix[radial:stop, positions[rr], positions[cc]] = triangle
                matrix[radial:stop, positions[cc], positions[rr]] = triangle.conj()
            else:
                triangle = jnp.where(rr == cc, triangle.real, triangle)
                matrix = matrix.at[radial:stop, positions[rr], positions[cc]].set(triangle, unique_indices=True)
                matrix = matrix.at[radial:stop, positions[cc], positions[rr]].set(triangle.conj(), unique_indices=True)
                matrix.block_until_ready()
    return matrix
