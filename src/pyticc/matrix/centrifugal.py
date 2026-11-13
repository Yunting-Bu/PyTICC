from collections.abc import Sequence
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from pyticc.basis.angle import lambda_plus
from pyticc.basis.channel import Channel, ChannelBasis, ChannelBasisElectricSF
from pyticc.fine_structure.atom_atom import FSAtomAtomBasis
from pyticc.fine_structure.atom_diatom import FSAtomDiatomBasis
from pyticc.fine_structure.channel import FSChannelBasis
from pyticc.fine_structure.diatom_diatom import FSDiatomDiatomBasis
from pyticc.hyperfine_structure.diatom_diatom import HFSDiatomDiatomBasis
from pyticc.system import MolInnerState

CentrifugalKey = tuple[MolInnerState, MolInnerState, int]


# ----------------------------------------------------------------------------------------
def _centrifugal_key(channel: Channel) -> CentrifugalKey:
    """Return the quantum numbers that identify one Coriolis-coupled K ladder."""
    return channel.mis_X, channel.mis_Y, channel.j_couple


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def get_Umat_BF(
    basis: ChannelBasis,
    channel_indices: Sequence[int] | None = None,
    *,
    coriolis: bool = True,
) -> NDArray[np.float64]:
    r"""
    Get the dimensionless centrifugal matrix in the body-fixed representation.

    The matrix contains the diagonal centrifugal terms and, when coriolis is True,
    the nearest-neighbor K-to-K+1 Coriolis couplings. Its row and column order follows
    channel_indices, or the complete channel basis when channel_indices is None.

    For molecule-exchange-adapted AB+CD channels this same expression is
    T_eta.T U T_eta: exchange preserves each canonical state-pair/j12 ladder,
    and the expansion coefficients are independent of K. No additional
    exchange normalization is applied to the retained ladder matrix elements.

    Inputs:
        basis: ChannelBasis - complete field-free channel basis
        channel_indices: Sequence[int] | None - selected complete-basis positions,
            shape (n_selected_channel,)
        coriolis: bool - whether to include nearest-neighbor Coriolis couplings

    Returns:
        Umat: NDArray[np.float64] - dimensionless body-fixed centrifugal matrix,
            shape (n_selected_channel, n_selected_channel)
    """
    if channel_indices is None:
        indices = tuple(range(basis.n_channel))
    else:
        indices = tuple(channel_indices)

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


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def get_Umat_ElectricSF(
    basis: ChannelBasisElectricSF,
    channel_indices: Sequence[int] | None = None,
) -> NDArray[np.float64]:
    r"""
    Get the dimensionless centrifugal matrix in the space-fixed representation.

    Formula:
        For the SF channel

        |eta; M> = |phi_{alpha m}> |l m_l>,

        the end-over-end operator is diagonal:

        U_{eta' eta}^{SF}
          = <eta'|L^2|eta>
          = l(l+1) delta_{eta' eta}.

        There are no Coriolis off-diagonal elements in this uncoupled SF basis.
        Row and column order follows channel_indices, or the complete channel
        basis when channel_indices is None.

    Inputs:
        basis: ChannelBasisElectricSF - complete electric-field SF channel basis
        channel_indices: Sequence[int] | None - selected complete-basis
            positions, shape (n_selected_channel,)

    Returns:
        Umat: NDArray[np.float64] - dimensionless diagonal SF centrifugal
            matrix, shape (n_selected_channel, n_selected_channel)
    """
    if channel_indices is None:
        indices = tuple(range(basis.n_channel))
    else:
        indices = tuple(channel_indices)

    diagonal = np.asarray([basis[index].l * (basis[index].l + 1) for index in indices], dtype=np.float64)
    return np.diag(diagonal)


# ----------------------------------------------------------------------------------------
def get_Umat_FS_BF(
    basis: FSChannelBasis,
    channel_indices: Sequence[int] | None = None,
    *,
    coriolis: bool = True,
) -> NDArray[np.float64]:
    r"""
    Return the BF centrifugal matrix for integer or half-integer open-shell channels.

    Formula:
        U_KK = J(J+1)+j(j+1)-2K^2,

        U_{K+1,K} = -b_K sqrt[J(J+1)-K(K+1)]
          sqrt[j(j+1)-K(K+1)],

        where b_K=sqrt(2) at the parity-adapted K=0 boundary and one otherwise.
        For half-integer J and j, the primitive Coriolis coupling between
        K=+1/2 and K=-1/2 becomes the diagonal boundary term

        Delta U_(1/2,1/2) = -s (J+1/2)(j+1/2),
        s = P epsilon (-1)^(j-J).

    Inputs:
        basis: FSChannelBasis - fixed-(J,P) fine-structure channels
        channel_indices: Sequence[int] | None - selected complete-basis positions
        coriolis: bool - retain signed-K Coriolis coupling, including the
            folded +/-1/2 diagonal term; False gives strict CS

    Returns:
        matrix: NDArray[np.float64] - dimensionless centrifugal matrix
    """
    indices = range(basis.n_channel) if channel_indices is None else channel_indices
    channels = tuple(basis[index] for index in indices)
    rows = [((c.block, c.tau), basis.monomer.blocks[c.block].two_j, c.two_K, basis.monomer.blocks[c.block].parity) for c in channels]
    return _get_Umat_FS_ladders(basis.two_J, basis.system_parity, rows, coriolis=coriolis)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def get_Umat_FS_DiatomDiatom_BF(
    basis: FSDiatomDiatomBasis,
    channel_indices: Sequence[int] | None = None,
    *,
    coriolis: bool = True,
) -> NDArray[np.float64]:
    r"""
    Return the BF centrifugal matrix for two fine-structure diatoms.

    Exchange adaptation preserves each canonical internal-state/j12 ladder;
    its coefficients are independent of K. The same expressions therefore
    give T_eta.T U T_eta on an exchange-adapted basis without extra factors.

    Formula:
        With ``j_12=j_X+j_Y`` and nonnegative parity-adapted helicity K,

        U_KK = J(J+1)+j_12(j_12+1)-2K^2,

        U_(K+1,K) = -b_K
          sqrt[J(J+1)-K(K+1)]
          sqrt[j_12(j_12+1)-K(K+1)],

        where ``b_K=sqrt(2)`` at the integer K=0 boundary and one otherwise.
        For half-integer J and j_12, folding the primitive K=-1/2 channel into
        the parity-adapted K=+1/2 channel adds

        Delta U_(1/2,1/2)
          = -s (J+1/2)(j_12+1/2),

        s = P epsilon_X epsilon_Y (-1)^(j_12-J).

        The matrix is dimensionless. Its row and column order follows
        ``channel_indices`` or the complete basis order. Coriolis coupling is
        restricted to channels with identical monomer eigenlevels and j_12.

    Inputs:
        basis: FSDiatomDiatomBasis - fixed-(J,P) two-diatom channels
        channel_indices: Sequence[int] | None - selected complete-basis positions
        coriolis: bool - retain signed-K Coriolis coupling, including the
            folded +/-1/2 diagonal term; False gives strict CS

    Returns:
        matrix: NDArray[np.float64] - dimensionless BF centrifugal matrix,
            shape ``(n_selected,n_selected)``
    """
    indices = range(basis.n_channel) if channel_indices is None else channel_indices
    channels = tuple(basis[index] for index in indices)
    rows = [
        (
            (c.block_X, c.tau_X, c.block_Y, c.tau_Y, c.two_j12),
            c.two_j12,
            c.two_K,
            basis.monomer_X.blocks[c.block_X].parity * basis.monomer_Y.blocks[c.block_Y].parity,
        )
        for c in channels
    ]
    return _get_Umat_FS_ladders(basis.two_J, basis.system_parity, rows, coriolis=coriolis)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def get_Umat_FS_AtomDiatom_BF(
    basis: FSAtomDiatomBasis,
    channel_indices: Sequence[int] | None = None,
    *,
    coriolis: bool = True,
) -> NDArray[np.float64]:
    r"""
    Return the BF centrifugal matrix for a fine-structure atom and diatom.

    Formula:
        With ``j_12=j_X+j_Y`` and nonnegative parity-adapted helicity K,

        U_KK = J(J+1)+j_12(j_12+1)-2K^2,

        U_(K+1,K) = -b_K
          sqrt[J(J+1)-K(K+1)]
          sqrt[j_12(j_12+1)-K(K+1)],

        where ``b_K=sqrt(2)`` at the integer K=0 boundary and one otherwise.
        For half-integer J and j_12, folding the primitive K=-1/2 channel into
        the parity-adapted K=+1/2 channel adds

        Delta U_(1/2,1/2)
          = -s (J+1/2)(j_12+1/2),

        s = P epsilon_X epsilon_Y (-1)^(j_12-J),

        where ``epsilon_X`` is the intrinsic atomic parity. The matrix is
        dimensionless. Its row and column order follows ``channel_indices`` or
        the complete basis order. Coriolis coupling is restricted to channels
        with identical atomic level, molecular eigenlevel, and j_12.

    Inputs:
        basis: FSAtomDiatomBasis - fixed-(J,P) atom-diatom fine-structure
            channels
        channel_indices: Sequence[int] | None - selected complete-basis positions
        coriolis: bool - retain signed-K Coriolis coupling, including the
            folded +/-1/2 diagonal term; False gives strict CS

    Returns:
        matrix: NDArray[np.float64] - dimensionless BF centrifugal matrix,
            shape ``(n_selected,n_selected)``
    """
    indices = range(basis.n_channel) if channel_indices is None else channel_indices
    channels = tuple(basis[index] for index in indices)
    rows = [
        ((c.level_X, c.block_Y, c.tau_Y, c.two_j12), c.two_j12, c.two_K, basis.atom.atom_parity * basis.monomer_Y.blocks[c.block_Y].parity)
        for c in channels
    ]
    return _get_Umat_FS_ladders(basis.two_J, basis.system_parity, rows, coriolis=coriolis)


# ----------------------------------------------------------------------------------------


def _get_Umat_FS_ladders(
    two_J: int,
    system_parity: int,
    rows: Sequence[tuple[tuple[int, ...], int, int, int]],
    *,
    coriolis: bool = True,
) -> NDArray[np.float64]:
    r"""Build the shared parity-adapted centrifugal operator.

    Formula:
        U_KK=J(J+1)+j(j+1)-2K^2; U_(K+1,K)=-b_K
        sqrt[J(J+1)-K(K+1)] sqrt[j(j+1)-K(K+1)].
        b_0=sqrt(2), otherwise b_K=1. At K=1/2 add
        -P epsilon (-1)^(j-J)(J+1/2)(j+1/2) to the diagonal.
        These are normalized parity-adapted matrix elements. Strict CS
        omits both adjacent-K and folded half-integer Coriolis terms.

    Inputs:
        two_J: int - twice total angular momentum
        system_parity: int - total inversion parity
        rows: Sequence - (internal ladder key, twice-j, twice-K,
            internal parity product), in selected channel order
        coriolis: bool - include Coriolis terms

    Returns:
        matrix: NDArray[np.float64] - dimensionless operator in row order
    """
    matrix = np.zeros((len(rows), len(rows)), dtype=np.float64)
    J = two_J / 2.0
    groups: dict[tuple[int, ...], dict[int, int]] = {}
    for index, (key, two_j, two_K, epsilon) in enumerate(rows):
        j, K = two_j / 2.0, two_K / 2.0
        matrix[index, index] = J * (J + 1) + j * (j + 1) - 2 * K**2
        if coriolis and two_K == 1:
            phase = system_parity * epsilon * (-1) ** ((two_j - two_J) // 2)
            matrix[index, index] -= phase * (J + 0.5) * (j + 0.5)
        groups.setdefault(key, {})[two_K] = index
    if coriolis:
        for ladder in groups.values():
            for two_K, index in ladder.items():
                adjacent = ladder.get(two_K + 2)
                if adjacent is None:
                    continue
                j, K = rows[index][1] / 2.0, two_K / 2.0
                boundary = np.sqrt(2.0) if two_K == 0 else 1.0
                value = -boundary * lambda_plus(J, K) * lambda_plus(j, K)
                matrix[index, adjacent] = matrix[adjacent, index] = value
    return matrix


def _hfs_channel_indices(basis: HFSDiatomDiatomBasis, channel_indices: Sequence[int] | None) -> tuple[int, ...]:
    """Validate distinct complete-basis positions without silently overwriting K rows."""
    if not isinstance(basis, HFSDiatomDiatomBasis):
        raise TypeError("Expected an HFSDiatomDiatomBasis")
    if channel_indices is None:
        return tuple(range(len(basis)))
    indices = tuple(channel_indices)
    if any(isinstance(index, bool) or not isinstance(index, Integral) for index in indices):
        raise ValueError("Hyperfine channel indices must be integers")
    if any(index < 0 or index >= len(basis) for index in indices):
        raise IndexError("Hyperfine channel index out of range")
    if len(set(indices)) != len(indices):
        raise ValueError("Hyperfine channel indices must be unique")
    return tuple(int(index) for index in indices)


def get_Umat_HFS_DiatomDiatom_BF(
    basis: HFSDiatomDiatomBasis,
    channel_indices: Sequence[int] | None = None,
    *,
    coriolis: bool = True,
) -> NDArray[np.float64]:
    r"""Return the complete parity-adapted centrifugal operator for two HFS diatoms.

    Formula:
        In units of hbar, f_X+f_Y=f12 and f12+l=J. For a fixed internal
        ladder q=(block_X,tau_X,block_Y,tau_Y,2f12), use the normalized basis

        |q,K;JMP>=(|q,+K;JM>+s_q|q,-K;JM>)/sqrt[2(1+delta_K0)],
        s_q=P epsilon_X epsilon_Y (-1)^(f12-J), 0<=K<=min(J,f12).

        K is integer for integer J and half-integer for half-integer J.
        The dimensionless matrix U=<l^2> is zero between distinct q and has

        U_KK=J(J+1)+f12(f12+1)-2K^2,
        U_(K+1,K)=U_(K,K+1)=-b_K
          sqrt[J(J+1)-K(K+1)] sqrt[f12(f12+1)-K(K+1)],

        where b_0=sqrt(2) and b_K=1 otherwise. Folding +/-1/2 adds
        Delta U_(1/2,1/2)=-s_q (J+1/2)(f12+1/2). No other entries occur.
        K=0 is retained only when s_q=1, as imposed by the channel builder.
        The centrifugal energy is hbar^2 U/(2 mu R^2), where mu is the
        intermolecular reduced mass and R the separation of the monomer
        centers of mass. This function returns U without the radial factor.

        Whole-molecule exchange adaptation gives T_eta.T U T_eta. Its
        coefficients are independent of K and the operator preserves q,
        so the same canonical-ladder expressions apply without extra factors.

    Inputs:
        basis: HFSDiatomDiatomBasis - orthonormal fixed-(J,P) BF channels;
            block indices resolve (v,f,epsilon), tau resolves the HFS level
        channel_indices: Sequence[int] | None - unique nonnegative positions
            in the complete basis; None uses its full order. A partial K
            ladder returns the corresponding principal submatrix.
        coriolis: bool - True retains all Coriolis terms; False omits both
            adjacent-K and folded +/-1/2 terms and gives the strict-CS matrix

    Returns:
        matrix: NDArray[np.float64] - real symmetric dimensionless operator,
            shape (n_selected,n_selected), rows and columns in selected order;
            an empty selection gives shape (0,0)
    """
    indices = _hfs_channel_indices(basis, channel_indices)
    rows = [
        (
            (c.block_X, c.tau_X, c.block_Y, c.tau_Y, c.two_f12),
            c.two_f12,
            c.two_K,
            basis.monomer_X.blocks[c.block_X].parity * basis.monomer_Y.blocks[c.block_Y].parity,
        )
        for c in (basis[index] for index in indices)
    ]
    return _get_Umat_FS_ladders(basis.two_J, basis.system_parity, rows, coriolis=coriolis)


def get_Umat_FS_AtomAtom_BF(
    basis: FSAtomAtomBasis,
    channel_indices: Sequence[int] | None = None,
    *,
    coriolis: bool = True,
) -> NDArray[np.float64]:
    r"""Return the two-atom dimensionless BF centrifugal matrix.

    Formula:
        Use the normalized parity-adapted operator defined in
        _get_Umat_FS_ladders, with j=j_12, epsilon=epsilon_X epsilon_Y
        and ladder=(level_X,level_Y,2j_12).

    Inputs:
        basis: FSAtomAtomBasis - fixed-(J,P) channels
        channel_indices: Sequence[int] | None - selected channel positions
        coriolis: bool - include adjacent-K and folded K=1/2 terms

    Returns:
        matrix: NDArray[np.float64] - dimensionless operator in selected order
    """
    indices = range(basis.n_channel) if channel_indices is None else channel_indices
    epsilon = basis.monomer_X.atom_parity * basis.monomer_Y.atom_parity
    rows = [(basis[i].ladder, basis[i].two_j12, basis[i].two_K, epsilon) for i in indices]
    return _get_Umat_FS_ladders(basis.two_J, basis.system_parity, rows, coriolis=coriolis)
