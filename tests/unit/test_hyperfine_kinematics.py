from collections import defaultdict
from dataclasses import replace
from functools import cache
from math import sqrt

import numpy as np
import pytest
from sympy import Rational
from sympy.physics.wigner import clebsch_gordan

from pyticc.basis.podvr import VibPODVR
from pyticc.constants import energy_to_au
from pyticc.fine_structure import FSConstants, build_fs_diatom_diatom_channels, build_fs_monomer_basis
from pyticc.hyperfine_structure import (
    HFSConstants,
    HFSDiatomDiatomBasis,
    HFSDiatomDiatomChannel,
    NuclearSpinSpec,
    build_hfs_diatom_diatom_channels,
    build_hfs_monomer_basis,
)
from pyticc.match import get_Bmat_HFS_DiatomDiatom_BF_to_SF, transform_logD_BF_to_SF
from pyticc.match.asymptotic import get_Bmat_FS_DiatomDiatom_BF_to_SF
from pyticc.matrix import get_Umat_HFS_DiatomDiatom_BF
from pyticc.matrix.centrifugal import get_Umat_FS_DiatomDiatom_BF
from tests.hyperfine_models import h2_monomer, no_monomer, one_f_monomer


def _key(channel: HFSDiatomDiatomChannel) -> tuple[int, int, int, int, int]:
    return channel.block_X, channel.tau_X, channel.block_Y, channel.tau_Y, channel.two_f12


@cache
def _signed_sf_coefficient(two_J: int, two_f12: int, two_K: int, ell: int) -> float:
    return sqrt((2 * ell + 1) / (two_J + 1)) * float(
        clebsch_gordan(Rational(two_f12, 2), ell, Rational(two_J, 2), Rational(two_K, 2), 0, Rational(two_K, 2))
    )


def _assert_exact_sf_transform(basis: HFSDiatomDiatomBasis) -> None:
    U = get_Umat_HFS_DiatomDiatom_BF(basis)
    if not basis:
        assert U.shape == (0, 0)
        with pytest.raises(ValueError, match="At least one"):
            get_Bmat_HFS_DiatomDiatom_BF_to_SF(basis)
        return
    B, ell = get_Bmat_HFS_DiatomDiatom_BF_to_SF(basis)
    np.testing.assert_allclose(U, U.T, atol=0, rtol=0)
    np.testing.assert_allclose(B.T @ B, np.eye(len(basis)), atol=5e-14)
    np.testing.assert_allclose(B @ B.T, np.eye(len(basis)), atol=5e-14)
    np.testing.assert_array_equal(ell, np.rint(ell))
    np.testing.assert_allclose(B.T @ U @ B, np.diag(ell * (ell + 1)), atol=1e-11)
    np.testing.assert_allclose(B.T @ np.diag(basis.E_int) @ B, np.diag(basis.E_int), atol=2e-14)

    ladders = defaultdict(list)
    for index, channel in enumerate(basis):
        ladders[_key(channel)].append(index)
    reference = np.zeros_like(B)
    expected_orders = np.empty_like(ell)
    for positions in ladders.values():
        channel = basis[positions[0]]
        epsilon = basis.monomer_X.blocks[channel.block_X].parity * basis.monomer_Y.blocks[channel.block_Y].parity
        allowed = [
            orbital
            for orbital in range(abs(basis.two_J - channel.two_f12) // 2, (basis.two_J + channel.two_f12) // 2 + 1)
            if epsilon * (-1) ** orbital == basis.system_parity
        ]
        assert len(positions) == len(allowed)
        expected_orders[positions] = allowed
        for column, orbital in zip(positions, allowed, strict=True):
            for row in positions:
                reference[row, column] = sum(
                    coefficient * _signed_sf_coefficient(basis.two_J, channel.two_f12, signed_K, orbital)
                    for signed_K, coefficient in basis.signed_K_components(row)
                )
            highest_K = max(positions, key=lambda row: basis[row].two_K)
            if reference[highest_K, column] < 0:
                reference[:, column] *= -1
    np.testing.assert_array_equal(ell, expected_orders)
    np.testing.assert_allclose(B, reference, rtol=0, atol=4e-13)
    np.testing.assert_allclose(U, reference @ np.diag(expected_orders * (expected_orders + 1)) @ reference.T, rtol=0, atol=1e-11)


@pytest.mark.parametrize(
    ("two_fx", "two_fy", "two_J"),
    [(0, 0, 0), (0, 0, 2), (1, 0, 1), (3, 0, 1), (3, 2, 3), (2, 3, 7), (1, 1, 0), (1, 1, 4), (2, 2, 0), (2, 2, 4), (4, 4, 8), (5, 4, 9)],
)
@pytest.mark.parametrize("epsilon_Y", [-1, 1])
@pytest.mark.parametrize("P", [-1, 1])
def test_centrifugal_operator_and_transform_match_independent_exact_cg(two_fx: int, two_fy: int, two_J: int, epsilon_Y: int, P: int) -> None:
    basis = build_hfs_diatom_diatom_channels(one_f_monomer(two_fx), one_f_monomer(two_fy, epsilon_Y), two_J, P)
    _assert_exact_sf_transform(basis)


def test_integer_K0_boundary_has_sqrt_two_normalization() -> None:
    basis = build_hfs_diatom_diatom_channels(one_f_monomer(2), one_f_monomer(0), 2, 1)
    np.testing.assert_allclose(get_Umat_HFS_DiatomDiatom_BF(basis), [[4, -2 * sqrt(2)], [-2 * sqrt(2), 2]], atol=1e-15)
    _, ell = get_Bmat_HFS_DiatomDiatom_BF_to_SF(basis)
    np.testing.assert_array_equal(ell, [0, 2])


@pytest.mark.parametrize("P", [-1, 1])
def test_half_integer_folded_coriolis_term_is_retained_even_in_one_channel(P: int) -> None:
    basis = build_hfs_diatom_diatom_channels(one_f_monomer(3), one_f_monomer(0), 1, P)
    assert len(basis) == 1 and basis[0].two_K == 1
    np.testing.assert_array_equal(get_Umat_HFS_DiatomDiatom_BF(basis), [[4 + 2 * P]])
    np.testing.assert_array_equal(get_Umat_HFS_DiatomDiatom_BF(basis, coriolis=False), [[4]])
    _, ell = get_Bmat_HFS_DiatomDiatom_BF_to_SF(basis)
    np.testing.assert_array_equal(ell, [2 if P == 1 else 1])


def test_selected_rows_reorder_operator_and_preserve_transform_phase() -> None:
    basis = build_hfs_diatom_diatom_channels(one_f_monomer(4, energies=(0.0, 0.1)), one_f_monomer(2), 6, -1)
    U = get_Umat_HFS_DiatomDiatom_BF(basis)
    B, ell = get_Bmat_HFS_DiatomDiatom_BF_to_SF(basis)
    indices = np.random.default_rng(20261019).permutation(len(basis))
    selected_U = get_Umat_HFS_DiatomDiatom_BF(basis, indices)
    np.testing.assert_array_equal(selected_U, U[np.ix_(indices, indices)])
    selected_B, selected_ell = get_Bmat_HFS_DiatomDiatom_BF_to_SF(basis, indices)
    old_columns = {(_key(channel), int(ell[i])): i for i, channel in enumerate(basis)}
    columns = [old_columns[(_key(basis[index]), int(selected_ell[i]))] for i, index in enumerate(indices)]
    np.testing.assert_allclose(selected_B, B[np.ix_(indices, columns)], atol=2e-14)
    selected_basis = replace(basis, channels=tuple(basis[index] for index in indices))
    _assert_exact_sf_transform(selected_basis)

    one_key = _key(max(basis, key=lambda channel: channel.two_f12))
    complete = [i for i in indices if _key(basis[i]) == one_key]
    Bpart, ellpart = get_Bmat_HFS_DiatomDiatom_BF_to_SF(basis, complete)
    np.testing.assert_allclose(Bpart.T @ U[np.ix_(complete, complete)] @ Bpart, np.diag(ellpart * (ellpart + 1)), atol=2e-13)
    incomplete = complete[:-1]
    np.testing.assert_array_equal(get_Umat_HFS_DiatomDiatom_BF(basis, incomplete), U[np.ix_(incomplete, incomplete)])
    with pytest.raises(ValueError, match="complete K ladders"):
        get_Bmat_HFS_DiatomDiatom_BF_to_SF(basis, incomplete)


@pytest.mark.parametrize(("two_f", "two_J", "two_K_cut"), [(4, 4, 2), (5, 5, 1)])
def test_exact_transform_rejects_basis_helicity_truncation(two_f: int, two_J: int, two_K_cut: int) -> None:
    basis = build_hfs_diatom_diatom_channels(one_f_monomer(two_f), one_f_monomer(0), two_J, 1, two_K_cut=two_K_cut)
    with pytest.raises(ValueError, match="complete K ladders"):
        get_Bmat_HFS_DiatomDiatom_BF_to_SF(basis)


@pytest.mark.parametrize("P", [-1, 1])
@pytest.mark.parametrize("two_J", [1, 3, 7])
def test_zero_nuclear_spin_recovers_existing_fine_structure_kinematics(P: int, two_J: int) -> None:
    vib = VibPODVR(np.array([1.4]), np.array([0.0]), np.ones((1, 1)))
    fs_X = build_fs_monomer_basis(vib, (1, 3, 5), 2, 1, FSConstants(A=0.01, B=0.001, P=1e-6))
    fs_Y = build_fs_monomer_basis(vib, (0, 2, 4), 0, 0, FSConstants(B=0.002))
    left = build_hfs_monomer_basis(fs_X, NuclearSpinSpec((0, 0)), HFSConstants())
    right = build_hfs_monomer_basis(fs_Y, NuclearSpinSpec((0, 0)), HFSConstants())
    hfs = build_hfs_diatom_diatom_channels(left, right, two_J, P)
    fs = build_fs_diatom_diatom_channels(fs_X, fs_Y, two_J, P)
    lookup = {(c.block_X, c.tau_X, c.block_Y, c.tau_Y, c.two_j12, c.two_K): i for i, c in enumerate(fs)}
    indices = [lookup[(*_key(c), c.two_K)] for c in hfs]
    np.testing.assert_array_equal(get_Umat_HFS_DiatomDiatom_BF(hfs), get_Umat_FS_DiatomDiatom_BF(fs, indices))
    B, ell = get_Bmat_HFS_DiatomDiatom_BF_to_SF(hfs)
    old_B, old_ell = get_Bmat_FS_DiatomDiatom_BF_to_SF(fs, indices)
    np.testing.assert_array_equal(B, old_B)
    np.testing.assert_allclose(ell, old_ell, rtol=0, atol=2e-14)


def test_exactly_degenerate_tau_levels_are_never_mixed_by_kinematics() -> None:
    vib = VibPODVR(np.array([1.4]), np.array([0.0]), np.ones((1, 1)))
    fs = build_fs_monomer_basis(vib, (1,), 0, 1, FSConstants())
    left = build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 1)), HFSConstants(), two_f_values=(1,))
    assert all(block.energies.size == 2 for block in left.blocks)
    basis = build_hfs_diatom_diatom_channels(left, one_f_monomer(2), 3, 1)
    np.testing.assert_array_equal(basis.E_int, 0)
    _assert_exact_sf_transform(basis)
    B, _ = get_Bmat_HFS_DiatomDiatom_BF_to_SF(basis)
    for row, column in zip(*np.nonzero(B), strict=True):
        assert _key(basis[row]) == _key(basis[column])


@pytest.mark.parametrize("P", [-1, 1])
@pytest.mark.parametrize("two_J", [1, 3, 7, 11])
def test_noh2_full_coriolis_transform_and_log_derivative_round_trip(P: int, two_J: int) -> None:
    basis = build_hfs_diatom_diatom_channels(no_monomer(), h2_monomer(), two_J, P, E_X_cut=energy_to_au(8, "cm-1"), E_Y_cut=energy_to_au(400, "cm-1"))
    _assert_exact_sf_transform(basis)
    B, _ = get_Bmat_HFS_DiatomDiatom_BF_to_SF(basis)
    rng = np.random.default_rng(61)
    Y = rng.normal(size=(2, len(basis), len(basis)))
    Y += Y.transpose(0, 2, 1)
    transformed = transform_logD_BF_to_SF(Y, B)
    np.testing.assert_allclose(B @ transformed @ B.T, Y, atol=5e-14)


@pytest.mark.parametrize("two_J", [100, 101])
def test_high_J_eigenvalues_are_exact_integer_orbital_orders(two_J: int) -> None:
    two_f = 8 if two_J % 2 == 0 else 9
    basis = build_hfs_diatom_diatom_channels(one_f_monomer(two_f), one_f_monomer(0), two_J, -1)
    _assert_exact_sf_transform(basis)


@pytest.mark.parametrize("indices", [[0, 0], [0.0], [True]])
def test_kinematics_rejects_duplicate_or_noninteger_channel_indices(indices: list) -> None:
    basis = build_hfs_diatom_diatom_channels(one_f_monomer(2), one_f_monomer(0), 2, 1)
    for function in (get_Umat_HFS_DiatomDiatom_BF, get_Bmat_HFS_DiatomDiatom_BF_to_SF):
        with pytest.raises(ValueError, match="unique|integers"):
            function(basis, indices)


def test_empty_selection_and_out_of_range_indices() -> None:
    basis = build_hfs_diatom_diatom_channels(one_f_monomer(2), one_f_monomer(0), 2, 1)
    assert get_Umat_HFS_DiatomDiatom_BF(basis, []).shape == (0, 0)
    with pytest.raises(ValueError, match="At least one"):
        get_Bmat_HFS_DiatomDiatom_BF_to_SF(basis, [])
    for function in (get_Umat_HFS_DiatomDiatom_BF, get_Bmat_HFS_DiatomDiatom_BF_to_SF):
        for indices in ([-1], [len(basis)]):
            with pytest.raises(IndexError):
                function(basis, indices)
        with pytest.raises(TypeError, match="HFSDiatomDiatomBasis"):
            function(basis.monomer_X)
