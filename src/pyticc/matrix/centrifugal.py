from collections.abc import Sequence
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from pyticc.basis.angle import lambda_plus
from pyticc.basis.channel import Channel, ChannelBasis, ChannelBasisElectricSF
from pyticc.spin.channel import SpinChannelBasis
from pyticc.spin.electric_channel import FSElectricChannelBasis
from pyticc.system import MolInnerState

CentrifugalKey = tuple[MolInnerState, MolInnerState, int]


def _centrifugal_key(channel: Channel) -> CentrifugalKey:
    return channel.mis_X, channel.mis_Y, channel.j_couple


def get_Umat_BF(
    basis: ChannelBasis,
    channel_indices: Sequence[int] | None = None,
    *,
    coriolis: bool = True,
) -> NDArray[np.float64]:
    r"""Return the dimensionless closed-shell BF centrifugal matrix.

    This expression applies to atom--diatom, diatom--diatom, atom--triatom,
    and triatom--diatom channels. The coupled monomer angular momentum is
    ``j_couple``: it is the single molecular angular momentum for an atom
    collision and ``j_XY`` for two molecular collision partners.

    Formula:
        U[c'K',cK] = delta[c',c] {
            delta[K',K] [J(J+1) + j_c(j_c+1) - 2 K^2]
            - delta[K',K+1] sqrt(1+delta[K,0])
              lambda+(J,K) lambda+(j_c,K)
            - delta[K',K-1] sqrt(1+delta[K,1])
              lambda-(J,K) lambda-(j_c,K)
        },

        lambda+ (a,b) = sqrt[a(a+1)-b(b+1)],
        lambda- (a,b) = sqrt[a(a+1)-b(b-1)].

    Here ``c=(mis_X,mis_Y,j_couple)`` labels a K ladder, ``J=basis.Jtot``,
    and all angular momenta and U are dimensionless. The returned array uses
    the order of ``channel_indices`` on both axes. Setting ``coriolis=False``
    retains only the diagonal K terms.

    Inputs:
        basis: ChannelBasis - parity-adapted field-free BF channels
        channel_indices: Sequence[int] | None - selected global channel indices;
            None selects the complete basis
        coriolis: bool - whether to retain adjacent-K Coriolis couplings

    Returns:
        Umat: NDArray[np.float64] - dimensionless real symmetric centrifugal
            matrix, shape (n_selected,n_selected)
    """
    indices = tuple(range(basis.n_channel)) if channel_indices is None else tuple(channel_indices)
    channels = tuple(basis[index] for index in indices)
    Umat = np.zeros((len(channels), len(channels)), dtype=np.float64)

    groups: dict[CentrifugalKey, dict[int, int]] = {}
    for local_index, channel in enumerate(channels):
        K_to_index = groups.setdefault(_centrifugal_key(channel), {})
        K_to_index[channel.K] = local_index
        Umat[local_index, local_index] = basis.Jtot * (basis.Jtot + 1) + channel.j_couple * (channel.j_couple + 1) - 2 * channel.K**2

    if not coriolis:
        return Umat

    for K_to_index in groups.values():
        for K, local_index in K_to_index.items():
            next_index = K_to_index.get(K + 1)
            if next_index is None:
                continue
            channel = channels[local_index]
            boundary_factor = np.sqrt(2.0) if K == 0 else 1.0
            coupling = -boundary_factor * lambda_plus(basis.Jtot, K) * lambda_plus(channel.j_couple, K)
            Umat[local_index, next_index] = coupling
            Umat[next_index, local_index] = coupling

    return Umat


def get_Umat_ElectricSF(
    basis: ChannelBasisElectricSF | FSElectricChannelBasis,
    channel_indices: Sequence[int] | None = None,
) -> NDArray[np.float64]:
    """Get the dimensionless centrifugal matrix in an electric-field SF representation."""
    indices = tuple(range(basis.n_channel)) if channel_indices is None else tuple(channel_indices)
    diagonal = np.asarray([basis[index].l * (basis[index].l + 1) for index in indices], dtype=np.float64)
    return np.diag(diagonal)


def _spin_channel_indices(basis: SpinChannelBasis, channel_indices: Sequence[int] | None) -> tuple[int, ...]:
    if not isinstance(basis, SpinChannelBasis):
        raise TypeError("Expected a SpinChannelBasis")
    if channel_indices is None:
        return tuple(range(len(basis)))
    indices = tuple(channel_indices)
    if any(isinstance(i, bool) or not isinstance(i, Integral) for i in indices):
        raise ValueError("Channel indices must be integers")
    if any(i < 0 or i >= len(basis) for i in indices):
        raise IndexError("Channel index out of range")
    if len(set(indices)) != len(indices):
        raise ValueError("Channel indices must be unique")
    return tuple(int(i) for i in indices)


def _get_Umat_spin_ladders(
    two_J: int,
    system_parity: int,
    rows: Sequence[tuple[tuple[int, ...], int, int, int]],
    *,
    coriolis: bool = True,
) -> NDArray[np.float64]:
    """Build the shared parity-adapted BF centrifugal operator for integer or half-integer J."""
    matrix = np.zeros((len(rows), len(rows)), dtype=np.float64)
    J = two_J / 2.0
    groups: dict[tuple[int, ...], dict[int, int]] = {}
    for index, (key, two_fXY, two_K, epsilon) in enumerate(rows):
        fXY, K = two_fXY / 2.0, two_K / 2.0
        matrix[index, index] = J * (J + 1) + fXY * (fXY + 1) - 2 * K**2
        if coriolis and two_K == 1:
            phase = system_parity * epsilon * (-1) ** ((two_fXY - two_J) // 2)
            matrix[index, index] -= phase * (J + 0.5) * (fXY + 0.5)
        groups.setdefault(key, {})[two_K] = index
    if coriolis:
        for ladder in groups.values():
            for two_K, index in ladder.items():
                adjacent = ladder.get(two_K + 2)
                if adjacent is None:
                    continue
                fXY, K = rows[index][1] / 2.0, two_K / 2.0
                boundary = np.sqrt(2.0) if two_K == 0 else 1.0
                value = -boundary * lambda_plus(J, K) * lambda_plus(fXY, K)
                matrix[index, adjacent] = matrix[adjacent, index] = value
    return matrix


def get_Umat_spin_BF(
    basis: SpinChannelBasis,
    channel_indices: Sequence[int] | None = None,
    *,
    coriolis: bool = True,
) -> NDArray[np.float64]:
    """Return the unified BF centrifugal matrix U^{JP} = <(J - f_XY)^2> (Paper §6)."""
    indices = _spin_channel_indices(basis, channel_indices)
    rows = [
        (
            c.ladder,
            c.two_fXY,
            c.two_K,
            basis.monomer_X.blocks[c.block_X].parity * basis.monomer_Y.blocks[c.block_Y].parity,
        )
        for c in (basis[index] for index in indices)
    ]
    return _get_Umat_spin_ladders(basis.two_J, basis.system_parity, rows, coriolis=coriolis)
