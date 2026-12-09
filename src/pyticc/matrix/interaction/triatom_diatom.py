"""Streaming triatom-diatom interaction projection in the BAST frame."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import prod
from typing import cast

import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc.basis.angle import clebsch_gordan, norm_reduced_wigner_d, norm_YjK
from pyticc.basis.channel import ChannelBasis
from pyticc.basis.monomer import DiatomBasis
from pyticc.basis.triatom import TriatomBasis


@dataclass(frozen=True)
class _ChannelAmplitude:
    """Factorized weighted amplitude for one contracted scattering channel."""

    j_X: int
    j_Y: int
    j_XY: int
    K: int
    v_Y: int
    omega: tuple[int, ...]
    internal: tuple[NDArray[np.float64], ...]


@dataclass(frozen=True)
class TriatomDiatomVBasis:
    r"""PES-independent factorized basis for an ``ABC+DE`` interaction.

    The eight-dimensional quadrature grid is never expanded into a persistent
    ``(n_channel, n_grid)`` array. Channel amplitudes are generated in bounded
    tiles during contraction, following eqs. (33)--(38) of Zhang et al.

    Members:
        n_channel: int - number of complete scattering channels
        grid_shape: tuple[int,...] - grid axes ordered as
            ``(r1,r2,theta,beta_X,gamma_X,r3,alpha_Y,beta_Y)``
        channel_indices: dict[int,tuple[int,...]] - complete-basis positions
            grouped by the conserved interaction helicity K
        amplitudes: tuple[_ChannelAmplitude,...] - factorized channel rows in
            complete-basis order
        triatom: TriatomBasis - contracted ABC monomer basis
        diatom: DiatomBasis - contracted DE monomer basis
        cos_beta_X, gamma_X, alpha_Y, cos_beta_Y: NDArray[np.float64] - external
            angular quadrature nodes
        beta_X_weights, gamma_X_weights, alpha_Y_weights, beta_Y_weights:
            NDArray[np.float64] - corresponding quadrature weights
        rotation: dict[tuple[int,int,int],NDArray[np.float64]] - weighted
            standard ``d_tilde_(k,Omega)^j_X(beta_X)`` tables, equivalent to
            reference Fortran ``dm(j,Omega,k)`` under its ``exp(+i beta J_y)``
            convention
        polar_Y: dict[tuple[int,int],NDArray[np.float64]] - weighted DE polar tables
        dihedral_real, dihedral_imag: dict[tuple[int,int],NDArray[np.float64]] -
            weighted cosine and sine tables over ``(gamma_X,alpha_Y)``
        coupling: dict[tuple[int,int,int,int,int],float] - Clebsch-Gordan factors
        total_parity_sign: int - ``epsilon*(-1)**J`` selecting the K=0 cosine
            or sine dihedral branch
        wavefunction_cutoff: float - per-channel wavefunction screening threshold
        memory_mb: float - host workspace target for tiled contraction
    """

    n_channel: int
    grid_shape: tuple[int, ...]
    channel_indices: dict[int, tuple[int, ...]]
    amplitudes: tuple[_ChannelAmplitude, ...]
    triatom: TriatomBasis
    diatom: DiatomBasis
    cos_beta_X: NDArray[np.float64]
    beta_X_weights: NDArray[np.float64]
    gamma_X: NDArray[np.float64]
    gamma_X_weights: NDArray[np.float64]
    alpha_Y: NDArray[np.float64]
    alpha_Y_weights: NDArray[np.float64]
    cos_beta_Y: NDArray[np.float64]
    beta_Y_weights: NDArray[np.float64]
    rotation: dict[tuple[int, int, int], NDArray[np.float64]]
    polar_Y: dict[tuple[int, int], NDArray[np.float64]]
    dihedral_real: dict[tuple[int, int], NDArray[np.float64]]
    dihedral_imag: dict[tuple[int, int], NDArray[np.float64]]
    coupling: dict[tuple[int, int, int, int, int], float]
    total_parity_sign: int
    wavefunction_cutoff: float
    memory_mb: float


def _internal_amplitudes(
    triatom: TriatomBasis,
    j_X: int,
    K: int,
    t: int,
    parity_block_sign: int | None,
    cos_theta: NDArray[np.float64],
    theta_weights: NDArray[np.float64],
) -> tuple[tuple[int, ...], tuple[NDArray[np.float64], ...]]:
    """Build the weighted ``(r1,r2,theta)`` factor grouped by Omega."""
    radial_1 = triatom.radial_1
    radial_2 = triatom.radial_2
    if radial_1 is None or radial_2 is None:
        raise ValueError("Triatom-diatom projection requires radial PODVR data in TriatomBasis")

    block = triatom.block(j_X, K, parity_block_sign)
    columns = np.flatnonzero(block.t_indices == t)
    if columns.size != 1:
        raise ValueError(f"Triatomic state (j={j_X}, t={t}, K={K}) is not present in its contraction block")
    coefficients = block.coefficients[:, int(columns[0])]
    omega_values = tuple(sorted(int(value) for value in np.unique(block.qn[:, 1])))
    omega_positions = {omega: index for index, omega in enumerate(omega_values)}
    shape = (radial_1.grids.size, radial_2.grids.size, cos_theta.size)
    internal = [np.zeros(shape, dtype=np.float64) for _ in omega_values]
    sqrt_theta_weight = np.sqrt(theta_weights)

    for (j_theta, omega, v_1, v_2), coefficient in zip(block.qn, coefficients, strict=True):
        radial = np.multiply.outer(radial_1.wavefunctions[:, v_1], radial_2.wavefunctions[:, v_2])
        if triatom.exchange_parity != 0 and v_1 != v_2:
            radial_parity = triatom.exchange_parity * (-1) ** int(omega)
            radial += radial_parity * np.multiply.outer(radial_1.wavefunctions[:, v_2], radial_2.wavefunctions[:, v_1])
            radial /= np.sqrt(2.0)
        bend = sqrt_theta_weight * np.asarray(norm_YjK(int(j_theta), int(omega), cos_theta), dtype=np.float64)
        internal[omega_positions[int(omega)]] += coefficient * radial[:, :, None] * bend[None, None, :]

    return omega_values, tuple(np.ascontiguousarray(values) for values in internal)


def prepare(
    basis: ChannelBasis,
    triatom: TriatomBasis,
    diatom: DiatomBasis,
    cos_theta: NDArray[np.float64],
    theta_weights: NDArray[np.float64],
    cos_beta_X: NDArray[np.float64],
    beta_X_weights: NDArray[np.float64],
    gamma_X: NDArray[np.float64],
    gamma_X_weights: NDArray[np.float64],
    alpha_Y: NDArray[np.float64],
    alpha_Y_weights: NDArray[np.float64],
    cos_beta_Y: NDArray[np.float64],
    beta_Y_weights: NDArray[np.float64],
    *,
    wavefunction_cutoff: float = 1.0e-9,
    memory_mb: float = 512.0,
) -> TriatomDiatomVBasis:
    r"""Prepare the factorized full-dimensional ``ABC+DE`` interaction basis.

    Formula:
        For channel ``eta=(j_X,t,v_Y,j_Y,j_XY,K)``, the two real weighted
        amplitudes are

        ``WF_eta^(b)(l) = O_(l6,vY,jY) sum_(j0,Omega,v1,v2)``
        ``T_(chi,t) IMB_(chi,l1,l2,l3) IMA_(jX,Omega,jY,jXY,K,l4,l5,l7,l8)^(b)``,

        where ``b=1`` uses
        ``cos(Omega*gamma_X-k*alpha_Y)`` and ``b=2`` uses the corresponding
        sine. ``IMA`` contains

        ``sum_k <j_X k,j_Y(K-k)|j_XY K> d_tilde_(k,Omega)^j_X(beta_X)``
        ``Theta_(j_Y)^(K-k)(cos(beta_Y)) / sqrt(1+delta_(K0)delta_(Omega0))``.

        Every one-dimensional angular factor contains the square root of its
        quadrature weight. PODVR radial wavefunctions already contain the DVR
        transformation. During contraction, entries with
        ``abs(WF)<wavefunction_cutoff``
        are set to zero independently for every channel and component.

        ``V_eta',eta(R) = delta_(K'K)/(2*pi^2) sum_l V(R,l)``
        ``[WF_eta'^(1) WF_eta^(1) + WF_eta'^(2) WF_eta^(2)]`` for ``K>0``.
        For ``K=0``, only the cosine branch for ``epsilon*(-1)^J=+1`` or the
        sine branch for ``-1`` is retained and the prefactor is ``1/pi^2``.
        Angles are in radians, radial coordinates in bohr, and the returned
        interaction has the same energy unit as the PES.

    Inputs:
        basis: ChannelBasis - parity-adapted triatom-diatom channels
        triatom: TriatomBasis - ABC eigenstates and radial PODVR data
        diatom: DiatomBasis - DE rovibrational eigenstates
        cos_theta, theta_weights: NDArray[np.float64] - ABC bend nodes and weights
        cos_beta_X, beta_X_weights: NDArray[np.float64] - ABC external polar nodes and weights
        gamma_X, gamma_X_weights: NDArray[np.float64] - ABC azimuth nodes and weights
        alpha_Y, alpha_Y_weights: NDArray[np.float64] - DE azimuth nodes and weights
        cos_beta_Y, beta_Y_weights: NDArray[np.float64] - DE polar nodes and weights
        wavefunction_cutoff: float - non-negative wavefunction screening threshold
        memory_mb: float - positive host workspace target for tiled contraction

    Returns:
        V_basis: TriatomDiatomVBasis - factorized, memory-bounded interaction basis
    """
    if wavefunction_cutoff < 0.0 or not np.isfinite(wavefunction_cutoff):
        raise ValueError(f"wavefunction_cutoff must be finite and non-negative, but got {wavefunction_cutoff}")
    if memory_mb <= 0.0 or not np.isfinite(memory_mb):
        raise ValueError(f"memory_mb must be positive and finite, but got {memory_mb}")
    if triatom.radial_1 is None or triatom.radial_2 is None:
        raise ValueError("Triatom-diatom projection requires radial PODVR data in TriatomBasis")

    arrays = (
        cos_theta,
        theta_weights,
        cos_beta_X,
        beta_X_weights,
        gamma_X,
        gamma_X_weights,
        alpha_Y,
        alpha_Y_weights,
        cos_beta_Y,
        beta_Y_weights,
    )
    if any(np.asarray(values).ndim != 1 or np.asarray(values).size == 0 for values in arrays):
        raise ValueError("Triatom-diatom quadrature nodes and weights must be non-empty one-dimensional arrays")
    for nodes, weights, name in (
        (cos_theta, theta_weights, "theta"),
        (cos_beta_X, beta_X_weights, "beta_X"),
        (gamma_X, gamma_X_weights, "gamma_X"),
        (alpha_Y, alpha_Y_weights, "alpha_Y"),
        (cos_beta_Y, beta_Y_weights, "beta_Y"),
    ):
        if nodes.shape != weights.shape or np.any(weights <= 0.0):
            raise ValueError(f"{name} quadrature nodes and positive weights must have the same shape")

    internal_cache: dict[tuple[int, int, int, int], tuple[tuple[int, ...], tuple[NDArray[np.float64], ...]]] = {}
    amplitudes: list[_ChannelAmplitude] = []
    for channel in basis:
        if channel.mis_X.t is None or channel.mis_Y.v is None:
            raise TypeError("Triatom-diatom channels require triatom X and diatom Y")
        parity = basis.system_parity * (-1) ** (channel.mis_X.j + channel.mis_Y.j + channel.j_couple + basis.Jtot)
        canonical_K = 0 if channel.K == 0 else 1
        key = (channel.mis_X.j, canonical_K, channel.mis_X.t, parity if channel.K == 0 else 0)
        if key not in internal_cache:
            internal_cache[key] = _internal_amplitudes(
                triatom,
                channel.mis_X.j,
                channel.K,
                channel.mis_X.t,
                parity if channel.K == 0 else None,
                cos_theta,
                theta_weights,
            )
        omega, internal = internal_cache[key]
        amplitudes.append(
            _ChannelAmplitude(
                j_X=channel.mis_X.j,
                j_Y=channel.mis_Y.j,
                j_XY=channel.j_couple,
                K=channel.K,
                v_Y=channel.mis_Y.v,
                omega=omega,
                internal=internal,
            )
        )

    grid_shape = (
        triatom.radial_1.grids.size,
        triatom.radial_2.grids.size,
        cos_theta.size,
        cos_beta_X.size,
        gamma_X.size,
        diatom.rovib.grids.size,
        alpha_Y.size,
        cos_beta_Y.size,
    )
    channel_indices = {K: tuple(index for index, channel in enumerate(basis) if channel.K == K) for K in sorted({channel.K for channel in basis})}
    rotation: dict[tuple[int, int, int], NDArray[np.float64]] = {}
    polar_Y: dict[tuple[int, int], NDArray[np.float64]] = {}
    dihedral_real: dict[tuple[int, int], NDArray[np.float64]] = {}
    dihedral_imag: dict[tuple[int, int], NDArray[np.float64]] = {}
    coupling: dict[tuple[int, int, int, int, int], float] = {}
    beta_X = np.arccos(cos_beta_X)
    for amplitude in amplitudes:
        for omega in amplitude.omega:
            for k_X in range(-amplitude.j_X, amplitude.j_X + 1):
                k_Y = amplitude.K - k_X
                if abs(k_Y) > amplitude.j_Y:
                    continue
                rotation_key = (amplitude.j_X, k_X, omega)
                if rotation_key not in rotation:
                    rotation[rotation_key] = np.sqrt(beta_X_weights) * np.asarray(
                        norm_reduced_wigner_d(amplitude.j_X, k_X, omega, beta_X),
                        dtype=np.float64,
                    )
                polar_key = (amplitude.j_Y, k_Y)
                if polar_key not in polar_Y:
                    polar_Y[polar_key] = np.sqrt(beta_Y_weights) * np.asarray(
                        norm_YjK(amplitude.j_Y, k_Y, cos_beta_Y),
                        dtype=np.float64,
                    )
                dihedral_key = (omega, k_X)
                if dihedral_key not in dihedral_real:
                    phase = omega * gamma_X[:, None] - k_X * alpha_Y[None, :]
                    weight = np.sqrt(gamma_X_weights[:, None] * alpha_Y_weights[None, :])
                    dihedral_real[dihedral_key] = weight * np.cos(phase)
                    dihedral_imag[dihedral_key] = weight * np.sin(phase)
                coupling_key = (amplitude.j_X, k_X, amplitude.j_Y, amplitude.j_XY, amplitude.K)
                if coupling_key not in coupling:
                    coupling[coupling_key] = clebsch_gordan(
                        amplitude.j_X,
                        k_X,
                        amplitude.j_Y,
                        k_Y,
                        amplitude.j_XY,
                    )
    return TriatomDiatomVBasis(
        n_channel=basis.n_channel,
        grid_shape=grid_shape,
        channel_indices=channel_indices,
        amplitudes=tuple(amplitudes),
        triatom=triatom,
        diatom=diatom,
        cos_beta_X=np.asarray(cos_beta_X),
        beta_X_weights=np.asarray(beta_X_weights),
        gamma_X=np.asarray(gamma_X),
        gamma_X_weights=np.asarray(gamma_X_weights),
        alpha_Y=np.asarray(alpha_Y),
        alpha_Y_weights=np.asarray(alpha_Y_weights),
        cos_beta_Y=np.asarray(cos_beta_Y),
        beta_Y_weights=np.asarray(beta_Y_weights),
        rotation=rotation,
        polar_Y=polar_Y,
        dihedral_real=dihedral_real,
        dihedral_imag=dihedral_imag,
        coupling=coupling,
        total_parity_sign=basis.system_parity * (-1) ** basis.Jtot,
        wavefunction_cutoff=float(wavefunction_cutoff),
        memory_mb=float(memory_mb),
    )


def _channel_tile(
    basis: TriatomDiatomVBasis,
    amplitude: _ChannelAmplitude,
    grid_indices: tuple[NDArray[np.int64], ...],
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
    """Evaluate one weighted channel row on a flattened grid tile."""
    l_1, l_2, l_theta, l_beta_X, l_gamma_X, l_3, l_alpha_Y, l_beta_Y = grid_indices
    size = l_1.size
    use_real = amplitude.K != 0 or basis.total_parity_sign == 1
    use_imag = amplitude.K != 0 or basis.total_parity_sign == -1
    real = np.zeros(size, dtype=np.float64) if use_real else None
    imag = np.zeros(size, dtype=np.float64) if use_imag else None
    for omega, internal in zip(amplitude.omega, amplitude.internal, strict=True):
        internal_values = internal[l_1, l_2, l_theta]
        normalization = 1.0 / np.sqrt(1.0 + float(amplitude.K == 0 and omega == 0))
        for k_X in range(-amplitude.j_X, amplitude.j_X + 1):
            k_Y = amplitude.K - k_X
            if abs(k_Y) > amplitude.j_Y:
                continue
            coupling = basis.coupling[(amplitude.j_X, k_X, amplitude.j_Y, amplitude.j_XY, amplitude.K)]
            if coupling == 0.0:
                continue
            rotation = basis.rotation[(amplitude.j_X, k_X, omega)]
            polar_Y = basis.polar_Y[(amplitude.j_Y, k_Y)]
            dihedral_key = (omega, k_X)
            common = normalization * coupling * internal_values * rotation[l_beta_X] * polar_Y[l_beta_Y]
            if real is not None:
                real += common * basis.dihedral_real[dihedral_key][l_gamma_X, l_alpha_Y]
            if imag is not None:
                imag += common * basis.dihedral_imag[dihedral_key][l_gamma_X, l_alpha_Y]

    radial_Y = basis.diatom.rovib.WF_vj[l_3, amplitude.v_Y, amplitude.j_Y]
    if real is not None:
        real *= radial_Y
    if imag is not None:
        imag *= radial_Y
    return real, imag


def _potential_batches(
    basis: TriatomDiatomVBasis,
    potential: NDArray[np.float64],
) -> tuple[NDArray[np.float64], bool]:
    """Validate and flatten a scalar or radial-batched interaction grid."""
    n_grid = prod(basis.grid_shape)
    values = np.asarray(potential, dtype=np.float64)
    if values.shape == basis.grid_shape or values.shape == (n_grid,):
        return values.reshape(1, n_grid), False
    if values.ndim == len(basis.grid_shape) + 1 and values.shape[1:] == basis.grid_shape:
        return values.reshape(values.shape[0], n_grid), True
    if values.ndim == 2 and values.shape[1] == n_grid:
        return values, True
    raise ValueError(f"Potential grid has shape {values.shape}, but the triatom-diatom basis requires {basis.grid_shape} with optional leading R")


def contract(
    basis: TriatomDiatomVBasis,
    potential: NDArray[np.float64],
    channel_indices: Sequence[int] | None = None,
) -> NDArray[np.float64]:
    r"""Contract a full-dimensional PES in memory-bounded quadrature tiles.

    Formula:
        ``V_K = c_K sum_tiles [B_real diag(V) B_real.T``
        ``+ B_imag diag(V) B_imag.T]``, where ``c_0=1/pi^2`` and
        ``c_K=1/(2*pi^2)`` for ``K>0``. Only equal-K blocks are nonzero.
        The flattened grid uses C order and the axis ordering stored in
        :class:`TriatomDiatomVBasis`.

    Inputs:
        basis: TriatomDiatomVBasis - factorized quadrature basis
        potential: NDArray[np.float64] - PES with shape ``grid_shape`` or
            ``(n_R,*grid_shape)``
        channel_indices: Sequence[int] | None - optional complete-basis positions

    Returns:
        Vmat: NDArray[np.float64] - symmetric matrix with shape
            ``(n_channel,n_channel)`` or ``(n_R,n_channel,n_channel)``
    """
    indices = tuple(range(basis.n_channel)) if channel_indices is None else tuple(channel_indices)
    return contract_blocks(basis, potential, (indices,))[0]


def contract_blocks(
    basis: TriatomDiatomVBasis,
    potential: NDArray[np.float64],
    channel_blocks: Sequence[Sequence[int]],
) -> tuple[NDArray[np.float64], ...]:
    r"""Contract several exact, CS, or NNCC channel blocks in one grid traversal.

    Formula:
        Each requested block receives its equal-K submatrices from
        ``V_K = c_K sum_l B_K(l) V(l) B_K(l).T``. The union of requested rows
        is generated once per K and quadrature tile, so overlapping NNCC blocks
        do not repeat wavefunction construction. ``c_0=1/pi^2`` and
        ``c_K=1/(2*pi^2)`` for positive K.

    Inputs:
        basis: TriatomDiatomVBasis - factorized quadrature basis
        potential: NDArray[np.float64] - scalar or radial-batched PES grid
        channel_blocks: Sequence[Sequence[int]] - complete-basis positions for
            every independently propagated block

    Returns:
        matrices: tuple[NDArray[np.float64],...] - one symmetric interaction
            batch per requested block; a scalar PES omits the leading R axis
    """
    blocks = tuple(tuple(indices) for indices in channel_blocks)
    if not blocks:
        return ()
    for indices in blocks:
        if len(set(indices)) != len(indices) or any(index < 0 or index >= basis.n_channel for index in indices):
            raise ValueError("Each channel block must contain unique complete-basis positions")

    batches, batched = _potential_batches(basis, potential)
    outputs = [np.zeros((batches.shape[0], len(indices), len(indices)), dtype=np.float64) for indices in blocks]
    global_to_local = tuple({global_index: local_index for local_index, global_index in enumerate(indices)} for indices in blocks)
    selected_by_block_K = tuple(
        {
            K: tuple(index for index in group if index in positions)
            for K, group in basis.channel_indices.items()
            if any(index in positions for index in group)
        }
        for positions in global_to_local
    )
    union_by_K = {
        K: tuple(index for index in group if any(index in positions for positions in global_to_local))
        for K, group in basis.channel_indices.items()
        if any(any(index in positions for positions in global_to_local) for index in group)
    }
    max_channels = max((len(group) for group in union_by_K.values()), default=1)
    bytes_per_grid = 8 * (batches.shape[0] + 4 * max_channels) + 8 * len(basis.grid_shape)
    tile_size = max(1, min(prod(basis.grid_shape), int(basis.memory_mb * 1024**2 // bytes_per_grid)))
    n_grid = prod(basis.grid_shape)

    for start in range(0, n_grid, tile_size):
        stop = min(n_grid, start + tile_size)
        flat = np.arange(start, stop, dtype=np.int64)
        grid_indices = cast(tuple[NDArray[np.int64], ...], np.unravel_index(flat, basis.grid_shape))
        tile_potential = batches[:, start:stop]
        for K, union in union_by_K.items():
            real_rows: list[NDArray[np.float64]] = []
            imag_rows: list[NDArray[np.float64]] = []
            use_real = K != 0 or basis.total_parity_sign == 1
            use_imag = K != 0 or basis.total_parity_sign == -1
            for channel_index in union:
                real, imag = _channel_tile(basis, basis.amplitudes[channel_index], grid_indices)
                if real is not None:
                    real_rows.append(real)
                if imag is not None:
                    imag_rows.append(imag)
            B_real = np.stack(real_rows) if use_real else None
            B_imag = np.stack(imag_rows) if use_imag else None
            if basis.wavefunction_cutoff > 0.0:
                if B_real is not None:
                    B_real[np.abs(B_real) < basis.wavefunction_cutoff] = 0.0
                if B_imag is not None:
                    B_imag[np.abs(B_imag) < basis.wavefunction_cutoff] = 0.0
                active = np.zeros(stop - start, dtype=np.bool_)
                if B_real is not None:
                    active |= np.any(B_real != 0.0, axis=0)
                if B_imag is not None:
                    active |= np.any(B_imag != 0.0, axis=0)
                if not np.any(active):
                    continue
                tile_potential_K = tile_potential[:, active]
                if B_real is not None:
                    B_real = B_real[:, active]
                if B_imag is not None:
                    B_imag = B_imag[:, active]
            else:
                tile_potential_K = tile_potential

            union_position = {index: position for position, index in enumerate(union)}
            normalization = 1.0 / (np.pi**2 if K == 0 else 2.0 * np.pi**2)
            for block_index, (positions, selected_by_K) in enumerate(zip(global_to_local, selected_by_block_K, strict=True)):
                group = selected_by_K.get(K, ())
                if not group:
                    continue
                rows = np.asarray([union_position[index] for index in group], dtype=np.int64)
                selected_real = None if B_real is None else B_real[rows]
                selected_imag = None if B_imag is None else B_imag[rows]
                contribution = np.zeros((batches.shape[0], len(group), len(group)), dtype=np.float64)
                for radial_index, radial_potential in enumerate(tile_potential_K):
                    if selected_real is not None:
                        contribution[radial_index] += (selected_real * radial_potential[None, :]) @ selected_real.T
                    if selected_imag is not None:
                        contribution[radial_index] += (selected_imag * radial_potential[None, :]) @ selected_imag.T
                output_positions = np.asarray([positions[index] for index in group], dtype=np.int64)
                outputs[block_index][:, output_positions[:, None], output_positions[None, :]] += normalization * contribution

    matrices = tuple(0.5 * (output + np.swapaxes(output, -2, -1)) for output in outputs)
    logger.trace(f"Triatom-diatom contraction used grid tiles of at most {tile_size} points for {len(blocks)} blocks")
    return matrices if batched else tuple(matrix[0] for matrix in matrices)
