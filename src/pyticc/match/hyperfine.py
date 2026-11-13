"""Exact field-free BF/SF kinematics for two hyperfine diatoms."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from pyticc.hyperfine_structure.diatom_diatom import HFSDiatomDiatomBasis
from pyticc.matrix.centrifugal import _hfs_channel_indices, get_Umat_HFS_DiatomDiatom_BF


def get_Bmat_HFS_DiatomDiatom_BF_to_SF(
    basis: HFSDiatomDiatomBasis,
    channel_indices: Sequence[int] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Transform complete hyperfine BF helicity ladders to exact SF orbital channels.

    Formula:
        For each q=(block_X,tau_X,block_Y,tau_Y,2f12), independently solve

        U_q B_q = B_q diag[l(l+1)], B_q.T B_q = B_q B_q.T = 1,
        |J-f12|<=l<=J+f12, l integer, P=epsilon_X epsilon_Y (-1)^l.

        U_q is the dimensionless full-Coriolis operator <(J-f12)^2>, with
        angular momenta measured in hbar. The normalized signed-BF/SF
        overlap in the Condon--Shortley convention is

        A_(K,l)=sqrt[(2l+1)/(2J+1)] <f12 K,l 0|J K>,
        B_(K,l)=chi_l [A_(K,l)+s_q A_(-K,l)]/sqrt[2(1+delta_K0)],
        s_q=P epsilon_X epsilon_Y (-1)^(f12-J).

        Here K>=0 is the BF projection along the intermolecular vector R,
        and chi_l=+/-1 fixes the largest-K component to be nonnegative,
        matching the existing two-diatom fine-structure convention. B rows
        are normalized parity-adapted BF states and columns are orthonormal
        SF states. Each internal ladder retains its original selected
        column positions; l increases within those positions. Distinct
        monomer eigenlevels and f12 never mix, even at exact degeneracy.
        F_BF=B F_SF and Y_SF=B.T Y_BF B; B is real and dimensionless.

        Every selected q must contain its entire allowed K ladder. A K
        truncation cannot define this exact SF transformation and is
        rejected. Whole-molecule exchange adaptation commutes with this
        transformation because the exchange coefficients do not depend on K.

    Inputs:
        basis: HFSDiatomDiatomBasis - fixed-(J,P) two-diatom HFS channels
        channel_indices: Sequence[int] | None - unique nonnegative complete-
            basis positions; may reorder channels or select complete internal
            ladders. None uses the entire basis. Empty selections are rejected.

    Returns:
        Bmat: NDArray[np.float64] - real orthogonal transformation, shape
            (n_selected,n_selected), in the BF-row/SF-column order above
        ell: NDArray[np.float64] - exact nonnegative integer orbital quantum
            numbers stored as float64 for the matching API, shape (n_selected,)
    """
    indices = _hfs_channel_indices(basis, channel_indices)
    if not indices:
        raise ValueError("At least one two-diatom hyperfine channel is required")
    groups: dict[tuple[int, int, int, int, int], list[int]] = {}
    for local, global_index in enumerate(indices):
        channel = basis[global_index]
        key = (channel.block_X, channel.tau_X, channel.block_Y, channel.tau_Y, channel.two_f12)
        groups.setdefault(key, []).append(local)

    ladders = []
    for key, positions in groups.items():
        block_X, _, block_Y, _, two_f12 = key
        epsilon = basis.monomer_X.blocks[block_X].parity * basis.monomer_Y.blocks[block_Y].parity
        phase = basis.system_parity * epsilon * (-1) ** ((two_f12 - basis.two_J) // 2)
        expected_K = tuple(k for k in range(basis.two_J % 2, min(basis.two_J, two_f12) + 1, 2) if k != 0 or phase == 1)
        retained_K = tuple(basis[indices[position]].two_K for position in positions)
        if sorted(retained_K) != list(expected_K):
            raise ValueError(f"Exact BF-to-SF transformation requires complete K ladders; ladder {key} retains {retained_K}, expected {expected_K}")
        allowed_ell = np.asarray(
            [ell for ell in range(abs(basis.two_J - two_f12) // 2, (basis.two_J + two_f12) // 2 + 1) if epsilon * (-1) ** ell == basis.system_parity],
            dtype=np.float64,
        )
        ladders.append((positions, retained_K, allowed_ell))

    Umat = get_Umat_HFS_DiatomDiatom_BF(basis, indices)
    Bmat = np.zeros_like(Umat)
    ell = np.empty(len(indices), dtype=np.float64)
    for positions, retained_K, allowed_ell in ladders:
        eigenvalues, eigenvectors = np.linalg.eigh(Umat[np.ix_(positions, positions)])
        expected = allowed_ell * (allowed_ell + 1.0)
        tolerance = 128 * np.finfo(np.float64).eps * max(1.0, float(expected[-1]))
        if not np.allclose(eigenvalues, expected, rtol=0.0, atol=tolerance):
            raise ValueError("Hyperfine centrifugal spectrum does not match the exact SF orbital channels")
        highest_K = int(np.argmax(retained_K))
        eigenvectors *= np.where(eigenvectors[highest_K] < 0.0, -1.0, 1.0)
        Bmat[np.ix_(positions, positions)] = eigenvectors
        ell[positions] = allowed_ell
    return Bmat, ell
