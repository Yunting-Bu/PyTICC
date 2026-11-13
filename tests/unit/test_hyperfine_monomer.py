from math import sqrt

import numpy as np
import pytest

from pyticc.basis.podvr import VibPODVR
from pyticc.constants import AU2KHZ
from pyticc.fine_structure import FSConstants, FSMonomerBasis, build_fs_monomer_basis
from pyticc.hyperfine_structure import HFSConstants, HFSConstantsTable, HFSMonomerBasis, NuclearSpinSpec, build_hfs_monomer_basis


def _fs(
    two_j_values: tuple[int, ...] = (0, 2, 4),
    two_lambda_abs: int = 0,
    two_S: int = 0,
    constants: FSConstants | None = None,
    energy_zero: float | None = None,
) -> FSMonomerBasis:
    vib = VibPODVR(np.array([1.4]), np.array([0.0]), np.ones((1, 1)))
    return build_fs_monomer_basis(vib, two_j_values, two_lambda_abs, two_S, constants or FSConstants(B=0.001), energy_zero=energy_zero)


def _block(basis: HFSMonomerBasis, two_f: int, parity: int):
    return next(b for b in basis.blocks if b.two_f == two_f and b.parity == parity)


def test_h2_first_rotational_level_matches_independent_ramsey_formula() -> None:
    fs = _fs(constants=FSConstants.from_unit("cm-1", B=59.3398))
    c, d = 113.920, 57.643937891
    hfs = build_hfs_monomer_basis(
        fs,
        NuclearSpinSpec((1, 1), exchange_parity=-1),
        HFSConstants.from_unit("kHz", spin_rotation=(-c, -c), spin_spin_dipole=5 * d),
    )
    expected = [2 * c + 5 * d, c - 2.5 * d, -c + 0.5 * d]
    shifts = [float(_block(hfs, 2 * f, -1).relative_energies[0] * AU2KHZ) for f in range(3)]
    np.testing.assert_allclose(shifts, expected, rtol=0, atol=2e-10)
    assert abs(np.dot(shifts, [1, 3, 5])) < 1e-9
    for block in hfs.blocks:
        if block.parity == 1:
            np.testing.assert_array_equal(block.hfs_matrix, 0.0)
        for state in block.coupled_states:
            N = fs.blocks[state.block].two_j // 2
            assert (state.two_I, N % 2, block.parity) == ((0, 0, 1) if N % 2 == 0 else (2, 1, -1))


def test_h2_rank_two_mixes_N1_and_N3_at_fixed_f2() -> None:
    fs = _fs((2, 6))
    rotation, dipole = 0.007, 0.002
    hfs = build_hfs_monomer_basis(
        fs,
        NuclearSpinSpec((1, 1), exchange_parity=-1),
        HFSConstants(spin_rotation=(rotation, rotation), spin_spin_dipole=dipole),
    )
    block = _block(hfs, 4, -1)
    expected = np.array(
        [
            [rotation + 0.1 * dipole, -3 * sqrt(6) / 10 * dipole],
            [-3 * sqrt(6) / 10 * dipole, -4 * rotation + 0.4 * dipole],
        ]
    )
    np.testing.assert_allclose(block.hfs_matrix, expected, rtol=2e-14, atol=1e-16)
    np.testing.assert_allclose(block.relative_energies, np.linalg.eigvalsh(expected + np.diag([0.0, 0.010])), rtol=2e-14, atol=1e-16)
    assert np.all(np.abs(block.coefficients) > 0)
    np.testing.assert_allclose(block.primitive_coefficients.T @ block.primitive_coefficients, np.eye(2), atol=1e-14)


def test_zero_hyperfine_recovers_existing_fs_levels_and_one_shared_zero() -> None:
    fs = _fs((1, 3, 5), 2, 1, FSConstants(A=0.01, B=0.002, P=0.0001), energy_zero=0.123)
    hfs = build_hfs_monomer_basis(fs, NuclearSpinSpec((2, 1)), HFSConstants())
    assert hfs.fine_structure is fs and hfs.vib is fs.vib
    assert hfs.energy_zero == 0.123
    for block in hfs.blocks:
        reference = sorted(fs.blocks[s.block].energies[s.tau_fs] for s in block.coupled_states)
        np.testing.assert_allclose(block.energies, reference, rtol=0, atol=1e-15)
        np.testing.assert_allclose(block.transform.T @ block.transform, np.eye(len(reference)), atol=1e-14)
        np.testing.assert_allclose(block.primitive_coefficients.T @ block.primitive_coefficients, np.eye(len(reference)), atol=1e-14)


def test_small_shift_is_preserved_before_adding_large_reference() -> None:
    fs = _fs((2,), constants=FSConstants(B=5e6))
    constants = HFSConstants.from_unit("kHz", spin_rotation=(-113.920, -113.920), spin_spin_dipole=5 * 57.643937891)
    hfs = build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 1), exchange_parity=-1), constants)
    assert _block(hfs, 0, -1).energies[0] == _block(hfs, 2, -1).energies[0]
    assert _block(hfs, 0, -1).relative_energies[0] != _block(hfs, 2, -1).relative_energies[0]
    assert _block(hfs, 0, -1).relative_energies[0] * AU2KHZ == pytest.approx(516.059689455, rel=2e-15)


def test_fermi_contact_N0_spin_half_matches_two_angular_momenta() -> None:
    fs = _fs((1,), two_S=1)
    hfs = build_hfs_monomer_basis(fs, NuclearSpinSpec((2, 0)), HFSConstants(fermi=(0.01, 0.0)))
    assert _block(hfs, 1, 1).relative_energies[0] == pytest.approx(-0.01)
    assert _block(hfs, 3, 1).relative_energies[0] == pytest.approx(0.005)


def test_spin_rotation_is_N_equals_j_minus_S_not_j() -> None:
    fs = _fs((1, 3), two_S=1)
    hfs = build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 0)), HFSConstants(spin_rotation=(0.01, 0.0)))
    np.testing.assert_allclose(_block(hfs, 0, 1).hfs_matrix, 0.0, atol=1e-17)
    np.testing.assert_allclose(_block(hfs, 2, -1).relative_energies, [-0.01, 0.005], rtol=1e-13, atol=1e-15)
    assert abs(_block(hfs, 2, -1).hfs_matrix[0, 1]) > 1e-4


def test_inequivalent_nuclei_mix_I_and_match_three_spin_half_spectrum() -> None:
    fs = _fs((1,), two_S=1)
    a, b = 0.01, 0.03
    hfs = build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 1)), HFSConstants(fermi=(a, b)))
    block = _block(hfs, 1, 1)
    expected = -(a + b) / 4 + np.array([-1, 1]) * 0.5 * sqrt(a * a - a * b + b * b)
    np.testing.assert_allclose(block.relative_energies, expected, atol=1e-15)
    assert {s.two_I for s in block.coupled_states} == {0, 2}
    assert abs(block.hfs_matrix[0, 1]) > 1e-4
    assert _block(hfs, 3, 1).relative_energies[0] == pytest.approx((a + b) / 4)


def test_raw_nuclear_quadrupole_normalization_matches_fixed_rotor_formula() -> None:
    fs = _fs((2,))
    q = 0.01
    hfs = build_hfs_monomer_basis(fs, NuclearSpinSpec((2, 0)), HFSConstants(quadrupole=(q, 0.0)))
    expected = [-2 * q / sqrt(6), q / sqrt(6), -q / (5 * sqrt(6))]
    np.testing.assert_allclose([_block(hfs, 2 * f, -1).relative_energies[0] for f in range(3)], expected, atol=1e-15)


@pytest.mark.parametrize("parity", [-1, 1])
def test_axial_orbital_term_matches_projected_L_for_singlet_Pi(parity: int) -> None:
    fs = _fs((2,), two_lambda_abs=2)
    hfs = build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 0)), HFSConstants(orbital=(0.01, 0.0)))
    assert _block(hfs, 1, parity).relative_energies[0] == pytest.approx(-0.005)
    assert _block(hfs, 3, parity).relative_energies[0] == pytest.approx(0.0025)


def test_anisotropic_electron_nuclear_term_averages_to_zero_for_N0() -> None:
    fs = _fs((1,), two_S=1)
    hfs = build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 0)), HFSConstants(spin_dipole=(0.01, 0.0)))
    for block in hfs.blocks:
        if block.parity == 1:
            np.testing.assert_allclose(block.hfs_matrix, 0.0, atol=1e-16)


def test_offdiagonal_quadrupole_retains_both_Pi_electronic_parities() -> None:
    fs = _fs((2,), two_lambda_abs=2)
    hfs = build_hfs_monomer_basis(fs, NuclearSpinSpec((2, 0)), HFSConstants(quadrupole_offdiag=(0.01, 0.0)))
    for two_f in (0, 2, 4):
        plus, minus = _block(hfs, two_f, 1), _block(hfs, two_f, -1)
        assert abs(plus.relative_energies[0]) > 1e-6
        np.testing.assert_allclose(plus.relative_energies, -minus.relative_energies, atol=1e-15)


def test_offdiagonal_electron_nuclear_dipole_matches_Pi_half_projection() -> None:
    fs = _fs((1,), two_lambda_abs=2, two_S=1)
    d = 0.01
    hfs = build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 0)), HFSConstants(spin_dipole_offdiag=(d, 0.0)))
    for parity in (-1, 1):
        # For j=1/2, D = -2 epsilon/3 j; I.j is -3/4 or +1/4.
        expected = parity * d * np.array([0.5, -1 / 6])
        actual = [_block(hfs, two_f, parity).relative_energies[0] for two_f in (0, 2)]
        np.testing.assert_allclose(actual, expected, atol=1e-15)


def test_pair_scalar_constant_has_the_correct_singlet_triplet_offsets() -> None:
    fs = _fs((0,))
    hfs = build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 1)), HFSConstants(spin_spin_scalar=0.01))
    assert _block(hfs, 0, 1).relative_energies[0] == pytest.approx(-0.0075)
    assert _block(hfs, 2, 1).relative_energies[0] == pytest.approx(0.0025)


def test_v_resolved_tables_do_not_silently_reuse_v0_constants() -> None:
    vib = VibPODVR(np.array([1.3, 1.5]), np.array([0.0, 0.1]), np.eye(2))
    fs = build_fs_monomer_basis(vib, (0, 2), 0, 0, FSConstants(B=0.001))
    table = HFSConstantsTable(((0, HFSConstants()),))
    with pytest.raises(ValueError, match="v=1"):
        build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 1)), table)
    table = HFSConstantsTable(((0, HFSConstants()), (1, HFSConstants(spin_spin_scalar=0.01))))
    hfs = build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 1)), table)
    assert {b.v for b in hfs.blocks} == {0, 1}


def test_exchange_and_f_filters_reject_inconsistent_input() -> None:
    fs = _fs()
    with pytest.raises(ValueError, match="equal"):
        build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 1), exchange_parity=-1), HFSConstants(spin_rotation=(0.01, 0.02)))
    for values in [(), (-1,), (1.5,), (True,)]:
        with pytest.raises(ValueError):
            build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 1)), HFSConstants(), two_f_values=values)
    only = build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 1)), HFSConstants(), two_f_values=(2,))
    assert all(b.two_f == 2 for b in only.blocks)
