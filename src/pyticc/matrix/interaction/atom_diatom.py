"""Atom-diatom interaction-matrix basis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import prod
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.basis.angle import norm_YjK
from pyticc.basis.channel import ChannelBasis, ChannelBasisElectricSF
from pyticc.basis.monomer.diatom_electric import DiatomElectricBasis, diatom_electric_amplitude
from pyticc.basis.rovib import RovibBasis
from pyticc.matrix.interaction import VBasisBF


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AtomDiatomVBasisElectricSF:
    r"""
    Weighted SF basis and Jacobi-angle grid for an electric-field atom-diatom interaction.

    Formula:
        For a channel eta = (alpha,m,l,m_l) with M = m + m_l, define the
        reduced-grid index h = (p,q_r,q_R) and relative azimuth delta_d:

        Q_{eta,h}
          = A_{alpha m}(p,x_{r,q_r})
            P_tilde_l^{m_l}(x_{R,q_R})
            sqrt(w_{r,q_r} w_{R,q_R}).

        The azimuthal projection is evaluated before channel contraction:

        F_{k,d} = w_delta[d] cos(k delta_d)/(2 pi),

        Vbar_k(R,h) = sum_d F_{k,d} Delta V(R,h,d),

        V_{eta' eta}(R) = sum_h Q_{eta',h} Q_{eta,h}
                                  Vbar_{|m'-m|}(R,h).

        Here k=0,...,max(m)-min(m). This is an exact rearrangement of the
        same quadrature, with no truncation of its Fourier orders or channels.

        The PODVR radial index p is already a discrete orthonormal
        representation and therefore carries no additional quadrature weight.
        The Jacobi angle sampled by the PES is

        cos(gamma)
          = x_r x_R
            + sqrt(1-x_r^2) sqrt(1-x_R^2) cos(delta).

    Members:
        n_channel: int - number of SF channels
        grid_shape: tuple[int, int, int, int] - tensor-grid shape
            (n_podvr,n_theta_r,n_theta_R,n_delta)
        r: NDArray[np.float64] - PODVR bond-length nodes in bohr, shape
            (n_podvr,)
        gamma: NDArray[np.float64] - Jacobi angles in radians, shape
            (n_theta_r,n_theta_R,n_delta)
        Q: NDArray[np.float64] - weighted reduced basis Q_{eta,h}, shape
            (n_channel,n_podvr*n_theta_r*n_theta_R)
        fourier: NDArray[np.float64] - azimuthal weights F_{k,d}, shape
            (max(m)-min(m)+1,n_delta)
        projections: NDArray[np.int64] - signed m for each channel
    """

    n_channel: int
    grid_shape: tuple[int, int, int, int]
    r: NDArray[np.float64]
    gamma: NDArray[np.float64]
    Q: NDArray[np.float64]
    fourier: NDArray[np.float64]
    projections: NDArray[np.int64]


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AtomDiatomVBasisElectricSFDevice:
    """Device-resident electric-field SF contraction basis.

    Members:
        Q: jax.Array - reduced basis padded within each m group, shape
            (n_group,max_group_size,n_reduced_grid)
        fourier: jax.Array - azimuthal projection weights, shape (n_k,n_delta)
        left, right: jax.Array - upper-triangular pairs of m-group indices
        orders: jax.Array - |m_left-m_right| for each group pair
        positions: jax.Array - original channel order in the padded basis
    """

    Q: jax.Array
    fourier: jax.Array
    left: jax.Array
    right: jax.Array
    orders: jax.Array
    positions: jax.Array


# ----------------------------------------------------------------------------------------
def build_AtomDiatomVBasisElectricSF(
    basis: ChannelBasisElectricSF,
    monomer_basis: DiatomElectricBasis,
    cos_theta_r: NDArray[np.float64],
    theta_r_weights: NDArray[np.float64],
    cos_theta_R: NDArray[np.float64],
    theta_R_weights: NDArray[np.float64],
    delta: NDArray[np.float64],
    delta_weights: NDArray[np.float64],
) -> AtomDiatomVBasisElectricSF:
    r"""
    Build the weighted SF interaction basis for an electric-field atom-diatom system.

    Formula:
        With x_r = cos(theta_r), x_R = cos(theta_R), and
        delta = phi_r - phi_R, the common azimuth Phi = phi_R integrates to
        2 pi because every channel satisfies M = m + m_l. Including the four
        spherical-harmonic normalization factors gives

        V_{eta' eta}^M(R)
          = (1/(2 pi)) sum_p
            integral_{-1}^{1} dx_r
            integral_{-1}^{1} dx_R
            integral_{0}^{2 pi} d delta
            A_{alpha'm'}(p,x_r) A_{alpha m}(p,x_r)
            P_tilde_{l'}^{m_l'}(x_R) P_tilde_l^{m_l}(x_R)
            cos[(m-m')delta]
            Delta V(R,r_p,gamma).

        The relative-azimuth sum is factored using

        cos[(m-m')delta]
          = cos(m delta) cos(m' delta)
            + sin(m delta) sin(m' delta),

        Q contains sqrt(w_r w_R); the Fourier weights contain
        w_delta/(2 pi). No relative-azimuth axis is repeated in Q.
        A half-interval delta rule is valid only when its
        weights represent the complete [0,2 pi) integral, for example by
        doubling paired weights.

    Inputs:
        basis: ChannelBasisElectricSF - complete fixed-M electric-field SF
            channel basis
        monomer_basis: DiatomElectricBasis - fixed-m dressed monomer states
        cos_theta_r: NDArray[np.float64] - x_r nodes in [-1,1], shape
            (n_theta_r,)
        theta_r_weights: NDArray[np.float64] - x_r quadrature weights, shape
            (n_theta_r,)
        cos_theta_R: NDArray[np.float64] - x_R nodes in [-1,1], shape
            (n_theta_R,)
        theta_R_weights: NDArray[np.float64] - x_R quadrature weights, shape
            (n_theta_R,)
        delta: NDArray[np.float64] - relative azimuth nodes in [0,2 pi],
            shape (n_delta,)
        delta_weights: NDArray[np.float64] - weights representing integration
            over the complete [0,2 pi) interval, shape (n_delta,)

    Returns:
        V_basis: AtomDiatomVBasisElectricSF - weighted basis and PES geometry grid
    """
    x_r = np.asarray(cos_theta_r, dtype=np.float64)
    w_r = np.asarray(theta_r_weights, dtype=np.float64)
    x_R = np.asarray(cos_theta_R, dtype=np.float64)
    w_R = np.asarray(theta_R_weights, dtype=np.float64)
    delta_values = np.asarray(delta, dtype=np.float64)
    w_delta = np.asarray(delta_weights, dtype=np.float64)

    amplitudes: dict[int, NDArray[np.float64]] = {}
    angular_R: dict[tuple[int, int], NDArray[np.float64]] = {}
    sqrt_w_R = np.sqrt(w_R)
    grid_shape = (monomer_basis.grids.size, x_r.size, x_R.size, delta_values.size)
    Q = np.empty((basis.n_channel, prod(grid_shape[:-1])), dtype=np.float64)
    projections = np.asarray([channel.m for channel in basis], dtype=np.int64)
    max_order = int(np.ptp(projections)) if projections.size else 0
    fourier = np.cos(np.arange(max_order + 1)[:, None] * delta_values) * (w_delta / (2.0 * np.pi))

    for channel_index, channel in enumerate(basis):
        block = monomer_basis.block(channel.m)

        if channel.m not in amplitudes:
            amplitudes[channel.m] = diatom_electric_amplitude(block, x_r, w_r)
        angular_key = (channel.l, channel.m_l)
        if angular_key not in angular_R:
            angular_R[angular_key] = sqrt_w_R * np.asarray(norm_YjK(channel.l, channel.m_l, x_R), dtype=np.float64)
        Q[channel_index] = (amplitudes[channel.m][channel.alpha, :, :, None] * angular_R[angular_key][None, None, :]).reshape(-1)

    sin_theta_r = np.sqrt(np.clip(1.0 - x_r**2, 0.0, None))
    sin_theta_R = np.sqrt(np.clip(1.0 - x_R**2, 0.0, None))
    cos_gamma = (
        x_r[:, None, None] * x_R[None, :, None] + sin_theta_r[:, None, None] * sin_theta_R[None, :, None] * np.cos(delta_values)[None, None, :]
    )
    gamma = np.arccos(np.clip(cos_gamma, -1.0, 1.0))
    return AtomDiatomVBasisElectricSF(
        n_channel=basis.n_channel,
        grid_shape=grid_shape,
        r=np.asarray(monomer_basis.grids, dtype=np.float64),
        gamma=gamma,
        Q=Q,
        fourier=fourier,
        projections=projections,
    )


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def contract_electric_sf(
    V_basis: AtomDiatomVBasisElectricSF,
    potential: NDArray[np.float64],
    channel_indices: Sequence[int] | None = None,
) -> NDArray[np.float64]:
    r"""
    Contract a scalar interaction grid into the electric-field SF channel basis.

    Formula:
        For real Delta V(R,g), the SF matrix is evaluated entirely with real
        arrays:

        Vbar_k(R,h) = sum_d fourier[k,d] Delta V(R,h,d),

        V_{eta' eta}(R) = sum_h Q[eta',h] Q[eta,h]
                                  Vbar_{|m'-m|}(R,h),

        using

        cos[(m-m')delta]
          = cos(m delta) cos(m' delta)
            + sin(m delta) sin(m' delta).

        Because Delta V depends on delta only through cos(gamma), the exact
        imaginary part vanishes under the complete relative-azimuth integral.

    Inputs:
        V_basis: AtomDiatomVBasisElectricSF - prepared weighted electric-field
            SF basis
        potential: NDArray[np.float64] - potential with shape grid_shape or
            (n_R,*grid_shape)
        channel_indices: Sequence[int] | None - optional unique complete-basis
            positions in the requested output order

    Returns:
        Vmat: NDArray[np.float64] - symmetric matrix with shape
            (n_selected,n_selected), optionally preceded by n_R
    """
    values = np.asarray(potential, dtype=np.float64)
    n_grid = prod(V_basis.grid_shape)
    if values.shape == V_basis.grid_shape:
        batches = values.reshape(1, n_grid)
        batched = False
    elif values.ndim == len(V_basis.grid_shape) + 1 and values.shape[1:] == V_basis.grid_shape:
        batches = values.reshape(values.shape[0], n_grid)
        batched = True
    else:
        message = f"Potential grid has shape {values.shape}, but SF basis requires {V_basis.grid_shape} with an optional leading R axis"
        logger.error(message)
        raise ValueError(message)
    indices = tuple(range(V_basis.n_channel)) if channel_indices is None else tuple(channel_indices)
    positions = np.asarray(indices, dtype=np.int64)
    Q = V_basis.Q[positions]
    projections = V_basis.projections[positions]
    moments = np.einsum("rhd,kd->rkh", batches.reshape(batches.shape[0], -1, V_basis.grid_shape[-1]), V_basis.fourier, optimize=True)
    groups = [np.flatnonzero(projections == m) for m in np.unique(projections)]
    Vmat = np.empty((batches.shape[0], len(indices), len(indices)), dtype=np.float64)
    for left_index, rows in enumerate(groups):
        for columns in groups[left_index:]:
            order = abs(int(projections[rows[0]] - projections[columns[0]]))
            block = (Q[rows][None, :, :] * moments[:, order, None, :]) @ Q[columns].T
            Vmat[:, rows[:, None], columns] = block
            Vmat[:, columns[:, None], rows] = np.swapaxes(block, -2, -1)
    Vmat = 0.5 * (Vmat + np.swapaxes(Vmat, -2, -1))
    return Vmat if batched else Vmat[0]


# ----------------------------------------------------------------------------------------
@jax.jit
def _contract_electric_sf_device(
    Q: jax.Array,
    fourier: jax.Array,
    left: jax.Array,
    right: jax.Array,
    orders: jax.Array,
    positions: jax.Array,
    potential: jax.Array,
) -> jax.Array:
    """Project delta once, then evaluate all upper-triangular m-group products."""
    moments = jnp.einsum("rhd,kd->rkh", potential, fourier)
    blocks = (moments[:, orders, None, :] * Q[left][None, :, :, :]) @ jnp.swapaxes(Q[right], -2, -1)
    width = Q.shape[1]
    rows = left[:, None] * width + jnp.arange(width)
    columns = right[:, None] * width + jnp.arange(width)
    matrix = jnp.zeros((potential.shape[0], Q.shape[0] * width, Q.shape[0] * width), dtype=Q.dtype)
    matrix = matrix.at[:, rows[:, :, None], columns[:, None, :]].set(blocks)
    matrix = matrix.at[:, columns[:, None, :], rows[:, :, None]].set(blocks)
    matrix = matrix[:, positions[:, None], positions[None, :]]
    return 0.5 * (matrix + jnp.swapaxes(matrix, -2, -1))


# ----------------------------------------------------------------------------------------
def device_basis_electric_sf(V_basis: AtomDiatomVBasisElectricSF, device: JaxDevice) -> AtomDiatomVBasisElectricSFDevice:
    """Copy a reusable electric-field SF basis to one JAX device.

    Inputs:
        V_basis: AtomDiatomVBasisElectricSF - host contraction basis
        device: JaxDevice - destination contraction device

    Returns:
        basis_device: AtomDiatomVBasisElectricSFDevice - device basis arrays
    """
    projections = np.unique(V_basis.projections)
    groups = [np.flatnonzero(V_basis.projections == m) for m in projections]
    width = max((group.size for group in groups), default=0)
    Q = np.zeros((len(groups), width, V_basis.Q.shape[1]), dtype=np.float64)
    positions = np.empty(V_basis.n_channel, dtype=np.int64)
    for index, group in enumerate(groups):
        Q[index, : group.size] = V_basis.Q[group]
        positions[group] = index * width + np.arange(group.size)
    left, right = np.triu_indices(len(groups))
    orders = np.abs(projections[left] - projections[right])
    return AtomDiatomVBasisElectricSFDevice(
        Q=jax.device_put(Q, device),
        fourier=jax.device_put(V_basis.fourier, device),
        left=jax.device_put(left, device),
        right=jax.device_put(right, device),
        orders=jax.device_put(orders, device),
        positions=jax.device_put(positions, device),
    )


# ----------------------------------------------------------------------------------------
def contract_electric_sf_device(
    V_basis: AtomDiatomVBasisElectricSF,
    basis_device: AtomDiatomVBasisElectricSFDevice,
    potential: NDArray[np.float64] | jax.Array,
    device: JaxDevice,
    channel_indices: Sequence[int] | None = None,
) -> jax.Array:
    r"""Contract an electric-field SF interaction grid on one JAX device.

    Formula:
        Vbar_k(R,h) = sum_d fourier[k,d] Delta V(R,h,d),

        V_{eta' eta}(R) = sum_h Q[eta',h] Q[eta,h]
                                  Vbar_{|m'-m|}(R,h).

        Channels are grouped by signed m and zero-padded to a common group
        size. All upper-triangular group pairs are contracted in one batched
        matrix multiplication; padding is discarded in the requested channel
        order. No channels or azimuthal orders are dropped.

    Inputs:
        V_basis: AtomDiatomVBasisElectricSF - host basis metadata
        basis_device: AtomDiatomVBasisElectricSFDevice - device basis arrays
        potential: NDArray[np.float64] | jax.Array - scalar or radial-batched
            PES grid on the host or contraction device
        device: JaxDevice - contraction device
        channel_indices: Sequence[int] | None - optional complete-basis positions

    Returns:
        Vmat: jax.Array - symmetric device matrices, optionally preceded by R
    """
    values = potential if isinstance(potential, jax.Array) else np.asarray(potential, dtype=np.float64)
    n_grid = prod(V_basis.grid_shape)
    if values.shape == V_basis.grid_shape:
        batches = values.reshape(1, n_grid)
        batched = False
    elif values.ndim == len(V_basis.grid_shape) + 1 and values.shape[1:] == V_basis.grid_shape:
        batches = values.reshape(values.shape[0], n_grid)
        batched = True
    else:
        message = f"Potential grid has shape {values.shape}, but SF basis requires {V_basis.grid_shape} with an optional leading R axis"
        logger.error(message)
        raise ValueError(message)
    indices = tuple(range(V_basis.n_channel)) if channel_indices is None else tuple(channel_indices)
    if len(set(indices)) != len(indices) or any(index < 0 or index >= V_basis.n_channel for index in indices):
        message = "channel_indices must be unique complete-basis positions"
        logger.error(message)
        raise ValueError(message)
    positions = np.asarray(indices, dtype=np.int64)
    Vmat = _contract_electric_sf_device(
        basis_device.Q,
        basis_device.fourier,
        basis_device.left,
        basis_device.right,
        basis_device.orders,
        basis_device.positions[positions],
        jax.device_put(batches.reshape(batches.shape[0], -1, V_basis.grid_shape[-1]), device),
    )
    return Vmat if batched else Vmat[0]


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def prepare(
    basis: ChannelBasis,
    rovib: RovibBasis,
    cos_theta: NDArray[np.float64],
    theta_weights: NDArray[np.float64],
) -> VBasisBF:
    """Prepare the body-fixed interaction basis for an atom-diatom system."""
    grid_shape = (rovib.grids.size, cos_theta.size)
    n_grid = prod(grid_shape)
    sqrt_weight = np.sqrt(theta_weights)
    angular: dict[tuple[int, int], NDArray[np.float64]] = {}
    channel_indices: dict[int, tuple[int, ...]] = {}
    B_real: dict[int, NDArray[np.float64]] = {}

    for K in sorted({channel.K for channel in basis}):
        indices = tuple(index for index, channel in enumerate(basis) if channel.K == K)
        rows = np.empty((len(indices), n_grid), dtype=np.float64)
        for local_index, channel_index in enumerate(indices):
            channel = basis[channel_index]
            state = channel.mis_X if channel.mis_X.v is not None else channel.mis_Y
            v = cast(int, state.v)
            key = (state.j, K)
            if key not in angular:
                angular[key] = sqrt_weight * np.asarray(norm_YjK(state.j, K, cos_theta), dtype=np.float64)
            rows[local_index] = np.multiply.outer(rovib.WF_vj[:, v, state.j], angular[key]).reshape(-1)

        channel_indices[K] = indices
        B_real[K] = np.ascontiguousarray(rows)

    return VBasisBF(
        n_channel=basis.n_channel,
        grid_shape=grid_shape,
        channel_indices=channel_indices,
        B_real=B_real,
        B_imag=None,
    )


# ----------------------------------------------------------------------------------------
